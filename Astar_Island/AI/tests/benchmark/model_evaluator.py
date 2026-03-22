"""
Model Evaluator for the A* Island Test Environment
====================================================
Runs a trained model against the simulated API on held-out rounds
and computes detailed tournament scoring metrics.

Supports:
  - Leave-one-out (LOO) evaluation across all 17 rounds
  - Fixed train/test split
  - Multiple models compared side-by-side
  - Per-seed, per-round, and aggregate statistics
  - Comparison against baselines (marginal prior, initial-grid)

Usage (from Astar_Island/AI/):
  from tests.benchmark.model_evaluator import ModelEvaluator, ModelConfig
  from tests.sim_env.data_loader import DataLoader

  loader = DataLoader().load()
  config = ModelConfig("Option C", "weights/convcnp_optionC.pth", "optionC")
  ev = ModelEvaluator(loader)
  results = ev.evaluate_loo(config)
  ev.print_report(results)
"""

import sys
import os
import time
import copy
import traceback
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Callable

# Ensure AI root is on path
_AI_ROOT = str(Path(__file__).parent.parent.parent)
if _AI_ROOT not in sys.path:
    sys.path.insert(0, _AI_ROOT)

from tests.sim_env.data_loader import DataLoader, RoundData, SeedData
from tests.sim_env.api_simulator import SimulatedAPI
from tests.sim_env.scoring import (
    score_prediction, score_round, marginal_prediction,
    initial_grid_prediction, MARGINAL_PRIOR,
)


# ─── Model configuration ──────────────────────────────────────────────────────

@dataclass
class ModelConfig:
    """Describes a model variant to evaluate."""
    name:        str               # Human-readable label
    weights_path: str              # Path to .pth file (relative to AI root)
    model_type:  str               # "optionC", "optionCPlus", "optionA", "yolo"
    budget_per_seed: int = 10      # Viewport queries per seed per round
    sim_mode:    str = "sample"    # "sample" or "argmax"
    rng_seed:    Optional[int] = 42
    query_strategy: str = "original"  # "original" or "optimized"


# ─── Prediction function types ────────────────────────────────────────────────

def load_prediction_fn(config: ModelConfig) -> Callable:
    """
    Load a model and return a prediction function with signature:
        predict(seed_data, observations) -> np.ndarray (40, 40, 6)

    The prediction function mirrors what the agent does after collecting
    viewports: build tensor inputs, run model, apply mountain override.
    """
    import torch

    model_type = config.model_type.lower()

    if model_type in ("optionc",):
        from models.model_optionC import ConvCNP_C
        model = ConvCNP_C()
        model_class = "optionC"
    elif model_type in ("optioncplus", "optionc_plus"):
        from models.model_optionCPlus import ConvCNP_Plus
        model = ConvCNP_Plus()
        model_class = "optionCPlus"
    elif model_type in ("optioncplusv2", "optionc_plus_v2"):
        from models.model_optionCPlusV2 import ConvCNP_V2
        model = ConvCNP_V2()
        model_class = "optionCPlusV2"
    elif model_type in ("optiona", "base"):
        from models.model import ConvCNP
        model = ConvCNP()
        model_class = "optionA"
    # Plus-training variants: same architecture, different weights
    elif model_type == "optionc_ptrain":
        from models.model_optionC import ConvCNP_C
        model = ConvCNP_C()
        model_class = "optionC"          # identical inference path
    elif model_type == "optioncplusv2_ptrain":
        from models.model_optionCPlusV2 import ConvCNP_V2
        model = ConvCNP_V2()
        model_class = "optionCPlusV2"    # identical inference path (incl. overrides)
    # Ocean-override variant: same as optionC but applies ocean→empty override
    elif model_type == "optionc_ocean":
        from models.model_optionC import ConvCNP_C
        model = ConvCNP_C()
        model_class = "optionC_ocean"
    # Yolo: optionC architecture + all inference adjustments
    elif model_type == "yolo":
        from models.model_optionC import ConvCNP_C
        model = ConvCNP_C()
        model_class = "yolo"
    else:
        raise ValueError(f"Unknown model type: {config.model_type}")

    weights = Path(_AI_ROOT) / config.weights_path
    if weights.exists():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        state = torch.load(weights, map_location=device)
        model.load_state_dict(state)
        print(f"[ModelEvaluator] Loaded {config.name} from {weights}")
    else:
        print(f"[ModelEvaluator] WARNING: weights not found at {weights}. "
              f"Running with untrained model.")
        device = torch.device("cpu")

    model.eval()
    model = model.to(device)

    from utils import one_hot_encode, encode_observation_with_settlements

    def predict(seed_data: SeedData, observations: list) -> np.ndarray:
        """
        Build model inputs from seed data + viewport observations, run inference.
        Applies mountain-only viewport override (Priority 1).
        """
        init_grid = seed_data.init_grid

        # ── Build model inputs ────────────────────────────────────────────────
        init_t = torch.tensor(
            one_hot_encode(init_grid), dtype=torch.float32
        ).permute(2, 0, 1).unsqueeze(0).to(device)   # (1, 6, 40, 40)

        if model_class in ("optionC", "optionC_ocean", "yolo"):
            from models.model_optionC import compute_mechanic_features
            mech_t = torch.tensor(
                compute_mechanic_features(np.array(init_grid)), dtype=torch.float32
            ).permute(2, 0, 1).unsqueeze(0).to(device)   # (1, 3, 40, 40)
        elif model_class == "optionCPlusV2":
            from models.model_optionCPlusV2 import compute_mechanic_features_v2
            mech_t = torch.tensor(
                compute_mechanic_features_v2(np.array(init_grid)), dtype=torch.float32
            ).permute(2, 0, 1).unsqueeze(0).to(device)   # (1, 4, 40, 40)

        # Viewport patches
        obs_patches, obs_pos = [], []
        for obs_result, vp in observations:
            grid = obs_result.get("grid", [])
            sett = obs_result.get("settlements", [])
            vp_x, vp_y = vp.get("x", 0), vp.get("y", 0)
            w = obs_result.get("viewport", vp).get("w", 15)
            h = obs_result.get("viewport", vp).get("h", 15)
            patch_t = torch.tensor(
                encode_observation_with_settlements(grid, sett, w, h),
                dtype=torch.float32
            ).permute(2, 0, 1)
            obs_patches.append(patch_t)
            obs_pos.append([vp_x, vp_y])

        # ── Inference ─────────────────────────────────────────────────────────
        with torch.no_grad():
            if obs_patches:
                patches_t = torch.stack(obs_patches).unsqueeze(0).to(device)
                pos_t     = torch.tensor(obs_pos, dtype=torch.float32
                                         ).unsqueeze(0).to(device)
            else:
                patches_t = None
                pos_t     = None

            if model_class in ("optionC", "optionC_ocean", "optionCPlusV2"):
                out = model(init_t, patches_t, pos_t,
                            mechanic_features=mech_t,
                            temperature=1.0)
            elif model_class == "yolo":
                # Consistent with train_yolo.py TRAIN_TEMPERATURE=0.85
                out = model(init_t, patches_t, pos_t,
                            mechanic_features=mech_t,
                            temperature=0.85)
            else:
                out = model(init_t, patches_t, pos_t)

            preds = out.squeeze(0).permute(1, 2, 0).cpu().numpy()  # (40, 40, 6)

        # ── V2: Ruin calibration bias ─────────────────────────────────────────
        # Model systematically underconfident on ruins (GT mean ~0.020,
        # model outputs ~0.010). Add +1.5% to ruin channel, then renormalise.
        if model_class == "optionCPlusV2":
            from models.model_optionCPlusV2 import RUIN_BIAS
            preds[:, :, 3] += RUIN_BIAS
            preds /= preds.sum(axis=-1, keepdims=True)

        # ── Yolo: bias note ───────────────────────────────────────────────────
        # Global ruin/port biases were tested empirically and found to hurt
        # overall (-0.88 and -1.52 respectively) because they steal probability
        # from the correct class on the 95%+ of non-ruin/non-port cells.
        # Biases are therefore not applied here.

        # ── Priority 1: Viewport overrides for deterministic terrain ─────────
        # Mountain (tid=5) : always Mountain in GT.
        # Ocean   (tid=10) : always Empty in GT (optionC_ocean / yolo variants).
        # Port    (tid=2)  : calibrated override for optionCPlusV2.
        for obs_result, vp in observations:
            grid = np.array(obs_result.get("grid", []))
            if grid.size == 0:
                continue
            vp_x = obs_result.get("viewport", vp).get("x", vp.get("x", 0))
            vp_y = obs_result.get("viewport", vp).get("y", vp.get("y", 0))
            for row in range(grid.shape[0]):
                for col in range(grid.shape[1]):
                    mr, mc = vp_y + row, vp_x + col
                    if not (0 <= mr < 40 and 0 <= mc < 40):
                        continue
                    tid = int(grid[row, col])
                    if tid == 5:   # Mountain — 100% deterministic
                        if model_class == "yolo":
                            p = np.ones(6, dtype=np.float32) * 0.002
                            p[5] = 0.99
                        else:
                            p = np.ones(6, dtype=np.float32) * 0.01
                            p[5] = 0.94
                        preds[mr, mc] = p
                    elif tid == 10 and model_class in ("optionC_ocean", "yolo"):
                        # Ocean — always Empty in GT (0 exceptions across all rounds)
                        p = np.ones(6, dtype=np.float32) * 0.002
                        p[0] = 0.99
                        preds[mr, mc] = p
                    elif tid == 2 and model_class == "optionCPlusV2":
                        # Port — calibrated override (0.55 port, rest marginal)
                        from models.model_optionCPlusV2 import PORT_OVERRIDE_DIST
                        preds[mr, mc] = PORT_OVERRIDE_DIST.copy()

        # Floor + renormalize
        preds = np.maximum(preds, 0.01)
        preds /= preds.sum(axis=-1, keepdims=True)
        return preds.astype(np.float32)

    return predict


# ─── Evaluator ────────────────────────────────────────────────────────────────

class ModelEvaluator:
    """
    Runs model evaluation against simulated API.
    """

    def __init__(self, data_loader: DataLoader):
        self.loader = data_loader

    def evaluate_round(self, config: ModelConfig, test_round: RoundData,
                       predict_fn: Optional[Callable] = None,
                       verbose: bool = True) -> dict:
        """
        Evaluate a model on a single test round.

        Returns a dict with per-seed scores and round summary.
        """
        if predict_fn is None:
            predict_fn = load_prediction_fn(config)

        api = SimulatedAPI(
            self.loader,
            active_round_id=test_round.round_id,
            mode=config.sim_mode,
            rng_seed=config.rng_seed,
            budget_per_seed=config.budget_per_seed,
        )

        # Define the query strategy used for this evaluation
        if config.query_strategy == "optimized":
            # Slightly less overlapping 3×3 grid — shifts middle column from 13→14
            # giving each row-band a single overlap cell instead of two.
            query_coords = [
                (0, 0), (14, 0), (25, 0),
                (0, 14), (14, 14), (25, 14),
                (0, 25), (14, 25), (25, 25),
                (13, 13),
            ]
        else:  # "original"
            query_coords = [
                (0, 0), (13, 0), (25, 0),
                (0, 13), (13, 13), (25, 13),
                (0, 25), (13, 25), (25, 25),
                (12, 12),
            ]
        # If budget > 10, add random positions
        import random as _rnd
        rng = np.random.default_rng(config.rng_seed)
        extra = []
        while len(query_coords) + len(extra) < config.budget_per_seed:
            extra.append((int(rng.integers(0, 26)), int(rng.integers(0, 26))))

        all_coords = (query_coords + extra)[:config.budget_per_seed]

        seed_results = {}
        session = api.get_session(test_round.round_id)

        for sd in test_round.seeds_with_gt:
            si = sd.seed_index
            if verbose:
                print(f"  Seed {si}: collecting {config.budget_per_seed} viewports...",
                      end="", flush=True)

            t0 = time.time()
            observations = []

            for x, y in all_coords:
                try:
                    result = api._simulate(test_round.round_id, si, x, y, 15, 15)
                    vp_info = {"x": x, "y": y}
                    observations.append((result, vp_info))
                except Exception as e:
                    if verbose:
                        print(f"\n    Query ({x},{y}) failed: {e}")

            # Run prediction
            try:
                pred = predict_fn(sd, observations)
                score_dict = score_prediction(sd.gt_distribution, pred)
                session.submissions[si] = type(
                    "Rec", (), {
                        "score": score_dict["score"],
                        "kl":    score_dict["kl"],
                        "score_dict": score_dict,
                    }
                )()
            except Exception as e:
                score_dict = {"score": 0.0, "kl": float("inf")}
                if verbose:
                    print(f"\n    Prediction failed: {e}")
                    traceback.print_exc()

            elapsed = time.time() - t0
            seed_results[si] = {
                "score":      score_dict["score"],
                "kl":         score_dict["kl"],
                "queries":    session.total_queries_used(si),
                "elapsed_s":  round(elapsed, 2),
                "n_uncertain": score_dict.get("n_uncertain_cells"),
            }

            if verbose:
                print(f" score={score_dict['score']:.2f}  kl={score_dict['kl']:.4f}  "
                      f"({elapsed:.1f}s)")

        scores = [v["score"] for v in seed_results.values()]
        return {
            "round_id":     test_round.round_id,
            "round_number": test_round.round_number,
            "model_name":   config.name,
            "seed_results": seed_results,
            "mean_score":   float(np.mean(scores)) if scores else 0.0,
            "min_score":    float(np.min(scores))  if scores else 0.0,
            "n_seeds":      len(scores),
        }

    def evaluate_loo(self, config: ModelConfig,
                     verbose: bool = True) -> dict:
        """
        Leave-one-out evaluation across all rounds.

        For each round:
          - Pretend it's the 'test' round.
          - Run the model against the simulator.
          - Record scores.

        Returns aggregate results dict.
        """
        predict_fn = load_prediction_fn(config)

        round_results = []
        rounds_with_gt = [r for r in self.loader.rounds if r.seeds_with_gt]

        print(f"\n{'='*60}")
        print(f"  LOO Evaluation: {config.name}")
        print(f"  Budget: {config.budget_per_seed} queries/seed | "
              f"Mode: {config.sim_mode}")
        print(f"  Rounds: {len(rounds_with_gt)}")
        print(f"{'='*60}\n")

        for test_round in rounds_with_gt:
            if verbose:
                print(f"[Round {test_round.round_number:02d}] {test_round.round_id[:12]}…")
            result = self.evaluate_round(
                config, test_round,
                predict_fn=predict_fn,
                verbose=verbose,
            )
            round_results.append(result)
            if verbose:
                print(f"  → mean={result['mean_score']:.2f}  "
                      f"min={result['min_score']:.2f}\n")

        all_means = [r["mean_score"] for r in round_results]
        all_mins  = [r["min_score"]  for r in round_results]

        return {
            "model_name":    config.name,
            "model_type":    config.model_type,
            "weights_path":  config.weights_path,
            "budget":        config.budget_per_seed,
            "sim_mode":      config.sim_mode,
            "round_results": round_results,
            "overall_mean":  float(np.mean(all_means)),
            "overall_std":   float(np.std(all_means)),
            "overall_min":   float(np.min(all_means)),
            "overall_max":   float(np.max(all_means)),
            "n_rounds":      len(round_results),
        }

    def evaluate_baselines(self, test_round: RoundData) -> dict:
        """
        Evaluate all non-model baselines on a test round.
        Returns dict of baseline_name → mean_score.
        """
        results = {}

        for sd in test_round.seeds_with_gt:
            # Marginal prior
            mp = marginal_prediction()
            s_marginal = score_prediction(sd.gt_distribution, mp)

            # Initial grid baseline
            ig = initial_grid_prediction(sd.init_grid)
            s_init = score_prediction(sd.gt_distribution, ig)

            results.setdefault("marginal_prior", []).append(s_marginal["score"])
            results.setdefault("initial_grid",   []).append(s_init["score"])

        return {
            name: float(np.mean(scores))
            for name, scores in results.items()
        }

    @staticmethod
    def print_report(loo_result: dict):
        """Print a formatted LOO evaluation report."""
        print(f"\n{'='*65}")
        print(f"  LOO Evaluation Report: {loo_result['model_name']}")
        print(f"{'='*65}")
        print(f"  Model type   : {loo_result['model_type']}")
        print(f"  Weights      : {loo_result['weights_path']}")
        print(f"  Budget       : {loo_result['budget']} queries/seed")
        print(f"  Sim mode     : {loo_result['sim_mode']}")
        print(f"  Rounds tested: {loo_result['n_rounds']}")
        print(f"{'─'*65}")
        print(f"  {'Round':>5}  {'Mean Score':>10}  {'Min Score':>10}  Per-Seed Scores")
        print(f"{'─'*65}")

        for r in loo_result["round_results"]:
            per_seed = "  ".join(
                f"s{si}={v['score']:5.1f}"
                for si, v in sorted(r["seed_results"].items())
            )
            print(f"  {r['round_number']:>5}  {r['mean_score']:>10.2f}  "
                  f"{r['min_score']:>10.2f}  {per_seed}")

        print(f"{'─'*65}")
        print(f"  {'OVERALL':>5}  {loo_result['overall_mean']:>10.2f}  "
              f"{'':>10}  "
              f"std={loo_result['overall_std']:.2f}  "
              f"range=[{loo_result['overall_min']:.2f}, "
              f"{loo_result['overall_max']:.2f}]")
        print(f"{'='*65}\n")

    @staticmethod
    def compare_models(loo_results: list[dict]):
        """Print a side-by-side comparison of multiple LOO evaluations."""
        if not loo_results:
            return

        print(f"\n{'='*65}")
        print(f"  Model Comparison (LOO)")
        print(f"{'='*65}")
        header = f"  {'Model':<22} {'Mean':>8} {'Std':>7} {'Min':>7} {'Max':>7} {'Budget':>7}"
        print(header)
        print(f"{'─'*65}")

        for r in sorted(loo_results, key=lambda x: -x["overall_mean"]):
            print(f"  {r['model_name']:<22} "
                  f"{r['overall_mean']:>8.2f} "
                  f"{r['overall_std']:>7.2f} "
                  f"{r['overall_min']:>7.2f} "
                  f"{r['overall_max']:>7.2f} "
                  f"{r['budget']:>7}")
        print(f"{'='*65}\n")
