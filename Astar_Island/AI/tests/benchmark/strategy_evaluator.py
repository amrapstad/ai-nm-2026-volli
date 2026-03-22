"""
Strategy Evaluator for the A* Island Test Environment
=======================================================
Answers: "Given a fixed model, which viewport query strategy maximises score?"

Tests strategies by:
  1. Running each strategy's queries through the simulated API.
  2. After each viewport, recomputing the model prediction.
  3. Scoring against GT at each budget step (score vs. queries curve).

Built-in strategies:
  agent_default   — current agent code's fixed 10-position grid
  grid_3x3        — uniform 3×3 covering most of 40×40
  entropy_greedy  — pick viewport maximising current prediction entropy
  random          — random viewports (Monte Carlo baseline)
  spiral          — spiral from map centre outward
  corners_first   — 4 corners + centre before filling in
  full_uniform    — densest uniform grid (25 positions)

Also evaluates:
  - Marginal value of each additional query (score gain per query)
  - Diminishing returns curve (where does the score plateau?)
  - Best 5-query subset (exhaustive search over combinations)
"""

import sys
import itertools
import numpy as np
from pathlib import Path
from typing import Callable, Optional
from copy import deepcopy

_AI_ROOT = str(Path(__file__).parent.parent.parent)
if _AI_ROOT not in sys.path:
    sys.path.insert(0, _AI_ROOT)

from tests.sim_env.data_loader import DataLoader, RoundData, SeedData
from tests.sim_env.viewport_sim import RoundSimulator, STRATEGIES
from tests.sim_env.scoring import score_prediction, tournament_score, MARGINAL_PRIOR
from tests.benchmark.model_evaluator import load_prediction_fn, ModelConfig


# ─── Strategy definitions ─────────────────────────────────────────────────────

def _random_positions(n: int, rng: np.random.Generator,
                      map_size: int = 40, vp: int = 15) -> list[tuple]:
    positions = []
    for _ in range(n):
        positions.append((
            int(rng.integers(0, map_size - vp + 1)),
            int(rng.integers(0, map_size - vp + 1)),
        ))
    return positions


def _entropy_greedy_positions(n: int, predict_fn: Callable,
                               seed_data: SeedData,
                               sim: RoundSimulator,
                               round_id: str,
                               rng: np.random.Generator,
                               map_size: int = 40, vp: int = 15) -> list[tuple]:
    """
    Adaptive: after each query, pick the next viewport that maximises
    the sum of prediction entropy over uncovered cells.
    """
    positions = []
    observations = []
    covered = np.zeros((map_size, map_size), dtype=bool)

    for _ in range(n):
        # Compute current model prediction
        pred = predict_fn(seed_data, observations)   # (40, 40, 6)
        p = np.clip(pred, 1e-8, 1.0)
        entropy_map = -(p * np.log(p)).sum(axis=-1)  # (40, 40)

        # Mask already-covered cells
        uncovered_entropy = entropy_map * (~covered).astype(float)

        # Sliding window sum to find best viewport
        best_score = -1.0
        best_xy = (0, 0)
        for y in range(map_size - vp + 1):
            for x in range(map_size - vp + 1):
                window_score = uncovered_entropy[y:y+vp, x:x+vp].sum()
                if window_score > best_score:
                    best_score = window_score
                    best_xy = (x, y)

        x, y = best_xy
        positions.append((x, y))

        # Execute the query and update state
        result = sim.simulate(round_id, seed_data.seed_index, x, y, vp, vp)
        observations.append((result, {"x": x, "y": y}))
        covered[y:y+vp, x:x+vp] = True

    return positions, observations


# All non-adaptive strategies as (x, y) lists
ALL_STRATEGIES = {
    **STRATEGIES,
    "grid_dense": [(x, y) for y in range(0, 40, 13) for x in range(0, 40, 13)],
    "centre_out": [
        (12, 12), (0, 12), (25, 12), (12, 0), (12, 25),
        (0, 0), (25, 0), (0, 25), (25, 25), (6, 6),
    ],
}

STRATEGY_DESCRIPTIONS = {
    "agent_default":  "Current agent: fixed 3×3 grid + centre (10 positions)",
    "grid_3x3":       "Uniform 3×3 non-overlapping viewports",
    "grid_uniform":   "Uniform 4-column × 3-row grid",
    "corners":        "4 corners + centre (5 positions)",
    "full_coverage":  "Dense uniform grid (25+ positions)",
    "grid_dense":     "Densest uniform 40-step grid (9 positions)",
    "centre_out":     "Centre-first, then spiral to corners",
    "entropy_greedy": "Adaptive: each query picks max-entropy uncovered region",
    "random":         "Random positions (repeated 5× for stability)",
}


# ─── Core Strategy Evaluator ──────────────────────────────────────────────────

class StrategyEvaluator:
    """
    Evaluates viewport query strategies on a dataset of rounds.

    For each strategy × round × seed:
      - Execute the strategy's queries in order
      - After every k queries (k=1..budget), compute model score
      - Record the score-vs-queries curve

    Answers:
      - Which strategy gets the best score at budget=10?
      - What is the marginal value of the 5th, 10th, 15th query?
      - Does entropy-greedy outperform fixed grids?
    """

    def __init__(self, data_loader: DataLoader,
                 model_config: ModelConfig,
                 predict_fn: Optional[Callable] = None):
        self.loader = data_loader
        self.config = model_config
        self.predict_fn = predict_fn or load_prediction_fn(model_config)

    def evaluate_strategy(self, strategy_name: str,
                          rounds: Optional[list[RoundData]] = None,
                          max_budget: int = 15,
                          n_random_repeats: int = 5,
                          verbose: bool = True) -> dict:
        """
        Evaluate a single strategy across all (or specified) rounds.

        Returns:
            {
              strategy_name, description,
              curve_mean:  np.ndarray (max_budget,)  — mean score at each step
              curve_std:   np.ndarray (max_budget,)  — std across seeds/rounds
              final_score: float                     — score at max_budget
              per_round:   list of per-round dicts
            }
        """
        if rounds is None:
            rounds = [r for r in self.loader.rounds if r.seeds_with_gt]

        rng = np.random.default_rng(self.config.rng_seed)
        all_curves = []   # list of (max_budget,) arrays

        per_round = []
        for rd in rounds:
            sim = RoundSimulator(rd, mode=self.config.sim_mode,
                                 rng_seed=self.config.rng_seed)
            for sd in rd.seeds_with_gt:
                if sd.gt_distribution is None:
                    continue

                if strategy_name == "random":
                    # Average over multiple random runs
                    seed_curves = []
                    for _ in range(n_random_repeats):
                        positions = _random_positions(max_budget, rng)
                        curve = self._run_single_seed(
                            sd, sim, rd.round_id, positions, max_budget
                        )
                        seed_curves.append(curve)
                    curve = np.mean(seed_curves, axis=0)
                elif strategy_name == "entropy_greedy":
                    _, obs = _entropy_greedy_positions(
                        max_budget, self.predict_fn, sd, sim, rd.round_id, rng
                    )
                    curve = self._score_cumulative_obs(sd, obs, max_budget)
                else:
                    positions = ALL_STRATEGIES.get(strategy_name, [])
                    if not positions:
                        raise ValueError(f"Unknown strategy: {strategy_name}")
                    curve = self._run_single_seed(
                        sd, sim, rd.round_id, positions, max_budget
                    )

                all_curves.append(curve)
                sim.reset_all()

            if verbose:
                mean_final = float(np.mean([c[-1] for c in all_curves[-len(rd.seeds_with_gt):]]))
                print(f"  [{rd.round_number:02d}] {strategy_name:<20} "
                      f"final_score={mean_final:.2f}")

        all_curves = np.array(all_curves)  # (N_samples, max_budget)
        return {
            "strategy_name":  strategy_name,
            "description":    STRATEGY_DESCRIPTIONS.get(strategy_name, ""),
            "curve_mean":     all_curves.mean(axis=0),
            "curve_std":      all_curves.std(axis=0),
            "final_score":    float(all_curves[:, -1].mean()),
            "final_std":      float(all_curves[:, -1].std()),
            "n_samples":      len(all_curves),
        }

    def compare_all_strategies(self, max_budget: int = 15,
                                verbose: bool = True) -> dict:
        """
        Run all strategies and return a comparison dict.
        """
        rounds = [r for r in self.loader.rounds if r.seeds_with_gt]
        results = {}

        print(f"\n{'='*60}")
        print(f"  Strategy Comparison — Budget 1..{max_budget}")
        print(f"  Model: {self.config.name}")
        print(f"  Rounds: {len(rounds)}")
        print(f"{'='*60}\n")

        strategy_list = list(ALL_STRATEGIES.keys()) + ["entropy_greedy", "random"]
        for name in strategy_list:
            if verbose:
                print(f"Evaluating: {name}")
            try:
                results[name] = self.evaluate_strategy(
                    name, rounds=rounds, max_budget=max_budget,
                    verbose=False,
                )
                if verbose:
                    print(f"  Final score @ budget={max_budget}: "
                          f"{results[name]['final_score']:.2f} "
                          f"± {results[name]['final_std']:.2f}")
            except Exception as e:
                print(f"  FAILED: {e}")
                import traceback; traceback.print_exc()

        return results

    def find_best_k_positions(self, k: int = 5,
                               test_round: Optional[RoundData] = None,
                               n_candidates: int = 100) -> dict:
        """
        Find the best fixed k-position subset by exhaustive or random search.

        For small k (≤5), we can try all C(candidate_positions, k) combinations.
        For larger k, we sample n_candidates random subsets.

        Returns the best positions found and their mean score.
        """
        if test_round is None:
            rounds = [r for r in self.loader.rounds if r.seeds_with_gt]
        else:
            rounds = [test_round]

        # Candidate positions: all multiples of 5 from (0,0) to (25,25)
        candidates = [(x, y) for y in range(0, 26, 5) for x in range(0, 26, 5)]

        if k <= 5 and len(candidates) <= 36:
            subsets = list(itertools.combinations(range(len(candidates)), k))
            if len(subsets) > 5000:
                # Too many: random sample
                rng = np.random.default_rng(42)
                subsets = [tuple(rng.choice(len(candidates), k, replace=False))
                           for _ in range(n_candidates)]
        else:
            rng = np.random.default_rng(42)
            subsets = [tuple(rng.choice(len(candidates), k, replace=False).tolist())
                       for _ in range(n_candidates)]

        best_score = -1.0
        best_positions = None
        scores = []

        for subset_idxs in subsets:
            positions = [candidates[i] for i in subset_idxs]
            subset_scores = []

            for rd in rounds:
                sim = RoundSimulator(rd, mode=self.config.sim_mode, rng_seed=42)
                for sd in rd.seeds_with_gt:
                    if sd.gt_distribution is None:
                        continue
                    curve = self._run_single_seed(
                        sd, sim, rd.round_id, positions, k
                    )
                    subset_scores.append(curve[-1])
                    sim.reset_all()

            mean_score = float(np.mean(subset_scores))
            scores.append((mean_score, positions))
            if mean_score > best_score:
                best_score = mean_score
                best_positions = positions

        scores.sort(key=lambda x: -x[0])

        return {
            "k":              k,
            "best_score":     best_score,
            "best_positions": best_positions,
            "top10":          scores[:10],
            "n_evaluated":    len(subsets),
        }

    def marginal_value_analysis(self, strategy_name: str = "agent_default",
                                 max_budget: int = 15) -> dict:
        """
        Compute the marginal score gain for each additional query.
        This reveals the law of diminishing returns for viewport queries.
        """
        result = self.evaluate_strategy(strategy_name, max_budget=max_budget,
                                         verbose=False)
        curve = result["curve_mean"]
        marginal = np.diff(np.concatenate([[0.0], curve]))   # gain at step k

        # Find elbow: where marginal gain drops below 10% of total gain
        total_gain = curve[-1] - curve[0]
        threshold  = 0.1 * total_gain / max_budget if total_gain > 0 else 0
        elbow = max_budget
        for i, m in enumerate(marginal):
            if i > 0 and m < threshold:
                elbow = i
                break

        return {
            "strategy_name": strategy_name,
            "score_curve":   curve.tolist(),
            "marginal_gains": marginal.tolist(),
            "optimal_budget": elbow,
            "total_gain":    float(total_gain),
            "gain_first5":   float(curve[min(4, len(curve)-1)] - curve[0]),
        }

    def print_comparison_table(self, results: dict, budget: int = 10):
        """Print a formatted strategy comparison table."""
        print(f"\n{'='*65}")
        print(f"  Strategy Comparison @ budget={budget}")
        print(f"{'='*65}")
        print(f"  {'Strategy':<22} {'Score':>8} {'±Std':>6}  {'@1q':>6} {'@5q':>6} {'Desc'}")
        print(f"{'─'*65}")

        sorted_results = sorted(results.items(),
                                key=lambda kv: -kv[1]["final_score"])
        for name, r in sorted_results:
            curve = r["curve_mean"]
            score_at_1 = curve[0] if len(curve) > 0 else 0.0
            score_at_5 = curve[4] if len(curve) > 4 else curve[-1]
            print(f"  {name:<22} {r['final_score']:>8.2f} {r['final_std']:>6.2f}  "
                  f"{score_at_1:>6.2f} {score_at_5:>6.2f}  "
                  f"{r['description'][:28]}")

        print(f"{'='*65}\n")

    # ── Private helpers ───────────────────────────────────────────────────────

    def _run_single_seed(self, seed_data: SeedData, sim: RoundSimulator,
                          round_id: str, positions: list[tuple],
                          max_budget: int) -> np.ndarray:
        """
        Execute positions in order, scoring after each query.
        Returns (max_budget,) array of scores.
        """
        observations = []
        scores = []

        for i, (x, y) in enumerate(positions[:max_budget]):
            result = sim.simulate(round_id, seed_data.seed_index, x, y, 15, 15)
            observations.append((result, {"x": x, "y": y}))

            pred = self.predict_fn(seed_data, observations)
            s = score_prediction(seed_data.gt_distribution, pred)
            scores.append(s["score"])

        # Pad to max_budget if fewer positions provided
        while len(scores) < max_budget:
            scores.append(scores[-1] if scores else 0.0)

        return np.array(scores[:max_budget])

    def _score_cumulative_obs(self, seed_data: SeedData,
                               observations: list, max_budget: int) -> np.ndarray:
        """Score after each obs in a pre-built observation list."""
        scores = []
        for i in range(1, min(len(observations), max_budget) + 1):
            pred = self.predict_fn(seed_data, observations[:i])
            s = score_prediction(seed_data.gt_distribution, pred)
            scores.append(s["score"])
        while len(scores) < max_budget:
            scores.append(scores[-1] if scores else 0.0)
        return np.array(scores[:max_budget])
