"""
API Simulator for the A* Island Test Environment
=================================================
Drop-in replacement for all API calls in utils.py.

The SimulatedAPI class patches the functions that agent.py / auto_runner.py
call so that no real HTTP requests are made. Use it as a context manager:

    with SimulatedAPI(data_loader, test_round_id) as api:
        run_agent(test_round_id, model_path="weights/prod/convcnp_optionC.pth")

Or imperatively:

    api = SimulatedAPI(data_loader)
    api.install()
    ...
    api.uninstall()
    results = api.get_results()

Endpoints implemented:
  make_request("GET",  "rounds")                → list of rounds
  make_request("GET",  f"rounds/{round_id}")    → initial states
  make_request("POST", "simulate", json=...)    → viewport result
  make_request("GET",  f"analysis/{rid}/{si}")  → ground truth
  make_request("POST", "submit",   json=...)    → accept prediction, score it
  make_request("GET",  f"my-predictions/{rid}") → submitted seeds
  make_request("GET",  "my-rounds")             → budget status

All state is tracked in-memory so multiple runs can be compared cleanly.
"""

import sys
import copy
import uuid
import numpy as np
from contextlib import contextmanager
from typing import Optional

from tests.sim_env.data_loader import DataLoader, RoundData
from tests.sim_env.viewport_sim import RoundSimulator
from tests.sim_env.scoring import score_prediction, entropy_weighted_kl


# ─── Submission record ────────────────────────────────────────────────────────

class SubmissionRecord:
    def __init__(self, round_id: str, seed_index: int,
                 prediction: np.ndarray, score_dict: dict):
        self.round_id   = round_id
        self.seed_index = seed_index
        self.prediction = prediction.copy()
        self.score_dict = score_dict   # from score_prediction()
        self.timestamp  = None

    @property
    def score(self) -> float:
        return self.score_dict["score"]

    @property
    def kl(self) -> float:
        return self.score_dict["kl"]


# ─── Session state per round ──────────────────────────────────────────────────

class RoundSession:
    def __init__(self, round_data: RoundData, mode: str, rng_seed: Optional[int]):
        self.round_data  = round_data
        self.simulator   = RoundSimulator(round_data, mode=mode, rng_seed=rng_seed)
        self.submissions: dict[int, SubmissionRecord] = {}   # seed_index → record
        self.queries_used: dict[int, int]             = {}   # seed_index → count
        self.queries_max:  int                        = 50

    def record_query(self, seed_index: int):
        self.queries_used[seed_index] = self.queries_used.get(seed_index, 0) + 1

    def total_queries_used(self, seed_index: int) -> int:
        return self.queries_used.get(seed_index, 0)

    def get_budget_remaining(self, seed_index: int) -> int:
        return max(0, self.queries_max - self.total_queries_used(seed_index))

    def is_budget_exceeded(self, seed_index: int) -> bool:
        return self.total_queries_used(seed_index) >= self.queries_max


# ─── Main API Simulator ───────────────────────────────────────────────────────

class SimulatedAPI:
    """
    Simulates the full A* Island API without network calls.

    Patches utils.make_request, utils.simulate, utils.fetch_round,
    utils.fetch_analysis, utils.submit_prediction so that existing
    agent code works unchanged.
    """

    def __init__(self, data_loader: DataLoader,
                 active_round_id: Optional[str] = None,
                 mode: str = "sample",
                 rng_seed: Optional[int] = 42,
                 budget_per_seed: int = 50,
                 enforce_budget: bool = True):
        """
        Args:
            data_loader:      Loaded DataLoader instance.
            active_round_id:  ID of the round to mark as "active" (simulates
                              the live round the agent should play).
                              If None, all rounds are marked "finished".
            mode:             Viewport simulation mode:
                              "sample"  — stochastic (realistic, default)
                              "argmax"  — deterministic MAP estimate
            rng_seed:         RNG seed for reproducibility.
            budget_per_seed:  Maximum queries per seed (default 50 = full budget).
            enforce_budget:   If True, raise BudgetExceededError when over budget.
        """
        self.data_loader      = data_loader
        self.active_round_id  = active_round_id
        self.mode             = mode
        self.rng_seed         = rng_seed
        self.budget_per_seed  = budget_per_seed
        self.enforce_budget   = enforce_budget

        # One RoundSession per round
        self._sessions: dict[str, RoundSession] = {}
        for rd in data_loader.rounds:
            rs = RoundSession(rd, mode=mode, rng_seed=rng_seed)
            rs.queries_max = budget_per_seed
            self._sessions[rd.round_id] = rs

        self._installed = False
        self._original_utils_fns: dict = {}

    # ── Context manager interface ──────────────────────────────────────────────

    def __enter__(self):
        self.install()
        return self

    def __exit__(self, *_):
        self.uninstall()

    # ── Install / Uninstall patches ───────────────────────────────────────────

    def install(self):
        """Patch utils module so agent code calls us instead of the real API."""
        if self._installed:
            return

        # Import utils from the AI root (agent.py's namespace)
        ai_root = str(__import__("pathlib").Path(__file__).parent.parent.parent)
        if ai_root not in sys.path:
            sys.path.insert(0, ai_root)

        import utils as _utils
        self._utils_module = _utils

        # Save originals
        self._original_utils_fns = {
            "make_request":        _utils.make_request,
            "fetch_round":         _utils.fetch_round,
            "simulate":            _utils.simulate,
            "fetch_analysis":      _utils.fetch_analysis,
            "submit_prediction":   _utils.submit_prediction,
        }

        # Patch
        _utils.make_request      = self._make_request
        _utils.fetch_round       = self._fetch_round
        _utils.simulate          = self._simulate
        _utils.fetch_analysis    = self._fetch_analysis
        _utils.submit_prediction = self._submit_prediction

        self._installed = True
        print("[SimulatedAPI] Installed — all API calls now use simulator.")

    def uninstall(self):
        """Restore original utils functions."""
        if not self._installed:
            return
        for name, fn in self._original_utils_fns.items():
            setattr(self._utils_module, name, fn)
        self._installed = False
        print("[SimulatedAPI] Uninstalled — API calls restored.")

    # ── Endpoint implementations ──────────────────────────────────────────────

    def _make_request(self, method: str, endpoint: str, **kwargs):
        """Route make_request calls to the appropriate handler."""
        method = method.upper()

        if endpoint == "rounds":
            return self._get_rounds()

        if endpoint.startswith("rounds/"):
            rid = endpoint.split("/", 1)[1]
            return self._get_round(rid)

        if endpoint == "simulate":
            payload = kwargs.get("json", {})
            return self._simulate_from_payload(payload)

        if endpoint.startswith("analysis/"):
            parts = endpoint.split("/")
            rid, si = parts[1], int(parts[2])
            return self._get_analysis(rid, si)

        if endpoint == "submit":
            payload = kwargs.get("json", {})
            return self._submit_from_payload(payload)

        if endpoint.startswith("my-predictions/"):
            rid = endpoint.split("/", 1)[1]
            return self._get_my_predictions(rid)

        if endpoint == "my-rounds":
            return self._get_my_rounds()

        raise NotImplementedError(f"Endpoint not implemented: {method} {endpoint}")

    def _get_rounds(self) -> list:
        rounds = []
        for i, rd in enumerate(self.data_loader.rounds):
            status = "active" if rd.round_id == self.active_round_id else "finished"
            rounds.append({
                "id":           rd.round_id,
                "round_number": rd.round_number,
                "status":       status,
                "seeds":        len(rd.seeds),
            })
        return rounds

    def _fetch_round(self, round_id: str) -> dict:
        return self._get_round(round_id)

    def _get_round(self, round_id: str) -> dict:
        rd = self.data_loader.get_round(round_id)
        return self.data_loader.as_fetch_round_response(round_id)

    def _simulate(self, round_id: str, seed_index: int,
                  x: int, y: int, w: int, h: int) -> dict:
        session = self._get_session(round_id)

        if self.enforce_budget and session.is_budget_exceeded(seed_index):
            raise RuntimeError(
                f"Budget exceeded: seed {seed_index} has used "
                f"{session.total_queries_used(seed_index)}/{session.queries_max} queries"
            )

        session.record_query(seed_index)
        result = session.simulator.simulate(round_id, seed_index, x, y, w, h)
        # Update the query counters in result to reflect our tracking
        result["queries_used"] = session.total_queries_used(seed_index)
        result["queries_max"]  = session.queries_max
        return result

    def _simulate_from_payload(self, payload: dict) -> dict:
        return self._simulate(
            round_id   = payload["round_id"],
            seed_index = int(payload["seed_index"]),
            x          = int(payload["viewport_x"]),
            y          = int(payload["viewport_y"]),
            w          = int(payload["viewport_w"]),
            h          = int(payload["viewport_h"]),
        )

    def _fetch_analysis(self, round_id: str, seed_index: int) -> dict:
        return self._get_analysis(round_id, seed_index)

    def _get_analysis(self, round_id: str, seed_index: int) -> dict:
        sd = self.data_loader.get_seed(round_id, seed_index)
        if sd.gt_distribution is None:
            raise ValueError(f"No ground truth for round {round_id} seed {seed_index}")
        return {
            "ground_truth": sd.gt_distribution.tolist(),
            "width":  40,
            "height": 40,
        }

    def _submit_prediction(self, round_id: str, seed_index: int,
                           predictions: np.ndarray) -> dict:
        return self._submit(round_id, seed_index, predictions)

    def _submit_from_payload(self, payload: dict) -> dict:
        pred_array = np.array(payload["prediction"], dtype=np.float32)
        return self._submit(
            round_id   = payload["round_id"],
            seed_index = int(payload["seed_index"]),
            predictions= pred_array,
        )

    def _submit(self, round_id: str, seed_index: int,
                predictions: np.ndarray) -> dict:
        # Apply the same floor + normalize the real API applies
        pred = np.maximum(predictions, 0.01)
        pred = pred / pred.sum(axis=-1, keepdims=True)

        sd = self.data_loader.get_seed(round_id, seed_index)
        if sd.gt_distribution is None:
            raise ValueError(f"No GT to score against for seed {seed_index}")

        score_dict = score_prediction(sd.gt_distribution, pred, apply_floor=False)

        rec = SubmissionRecord(round_id, seed_index, pred, score_dict)
        session = self._get_session(round_id)
        session.submissions[seed_index] = rec

        return {
            "status":     "accepted",
            "round_id":   round_id,
            "seed_index": seed_index,
            "score":      score_dict["score"],
            "kl":         score_dict["kl"],
        }

    def _get_my_predictions(self, round_id: str) -> list:
        session = self._get_session(round_id)
        return [
            {"seed_index": si, "round_id": round_id, "score": rec.score}
            for si, rec in session.submissions.items()
        ]

    def _get_my_rounds(self) -> list:
        result = []
        for rd in self.data_loader.rounds:
            session = self._sessions[rd.round_id]
            total_used = sum(session.queries_used.values())
            result.append({
                "id":           rd.round_id,
                "round_number": rd.round_number,
                "queries_max":  session.queries_max * len(rd.seeds),
                "queries_used": total_used,
            })
        return result

    # ── Results access ────────────────────────────────────────────────────────

    def get_session(self, round_id: str) -> RoundSession:
        return self._get_session(round_id)

    def get_round_results(self, round_id: str) -> dict:
        """
        Return full scoring results for a completed round.
        """
        session = self._get_session(round_id)
        rd      = self.data_loader.get_round(round_id)

        seed_scores = {}
        for sd in rd.seeds_with_gt:
            si = sd.seed_index
            if si in session.submissions:
                rec = session.submissions[si]
                seed_scores[si] = {
                    "score":         rec.score,
                    "kl":            rec.kl,
                    "queries_used":  session.total_queries_used(si),
                    "n_uncertain":   rec.score_dict["n_uncertain_cells"],
                    "n_mountain":    rec.score_dict["n_mountain_cells"],
                }
            else:
                seed_scores[si] = {
                    "score":        0.0,   # Missing submission = 0 score
                    "kl":           float("inf"),
                    "queries_used": session.total_queries_used(si),
                    "n_uncertain":  None,
                    "n_mountain":   None,
                }

        scores = [v["score"] for v in seed_scores.values()]
        return {
            "round_id":     round_id,
            "round_number": rd.round_number,
            "seed_scores":  seed_scores,
            "mean_score":   float(np.mean(scores)) if scores else 0.0,
            "min_score":    float(np.min(scores))  if scores else 0.0,
            "n_submitted":  len(session.submissions),
            "n_required":   len(rd.seeds_with_gt),
        }

    def get_all_results(self) -> list[dict]:
        """Return results for all rounds that had at least one submission."""
        results = []
        for rd in self.data_loader.rounds:
            session = self._sessions[rd.round_id]
            if session.submissions:
                results.append(self.get_round_results(rd.round_id))
        return results

    def print_results_table(self, round_id: Optional[str] = None):
        """Print a formatted results table."""
        if round_id:
            results = [self.get_round_results(round_id)]
        else:
            results = self.get_all_results()

        if not results:
            print("No results yet.")
            return

        print("\n" + "=" * 72)
        print(f"  {'Round':>4}  {'Mean Score':>10}  {'Min Score':>10}  "
              f"{'Submitted':>9}  {'Per-Seed Scores'}")
        print("─" * 72)
        all_means = []
        for r in results:
            per_seed = "  ".join(
                f"s{si}={v['score']:5.1f}"
                for si, v in sorted(r["seed_scores"].items())
                if v["score"] is not None
            )
            print(f"  {r['round_number']:>4}  {r['mean_score']:>10.2f}  "
                  f"{r['min_score']:>10.2f}  "
                  f"{r['n_submitted']:>4}/{r['n_required']:<4}  {per_seed}")
            all_means.append(r["mean_score"])

        if len(results) > 1:
            print("─" * 72)
            print(f"  {'OVERALL':>4}  {np.mean(all_means):>10.2f}  "
                  f"{'':>10}  {'':>9}")
        print("=" * 72 + "\n")

    # ── Internal ──────────────────────────────────────────────────────────────

    def _get_session(self, round_id: str) -> RoundSession:
        if round_id not in self._sessions:
            raise KeyError(f"Round {round_id} not loaded in simulator")
        return self._sessions[round_id]

    def reset(self, round_id: Optional[str] = None):
        """Reset submission state and query counters."""
        targets = [round_id] if round_id else list(self._sessions.keys())
        for rid in targets:
            session = self._sessions[rid]
            session.submissions.clear()
            session.queries_used.clear()
            session.simulator.reset_all()
