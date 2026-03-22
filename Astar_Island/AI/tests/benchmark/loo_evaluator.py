"""
True Leave-One-Out Evaluator
=============================
For each round:
  1. Train model from scratch on all OTHER rounds  (warm_start=False, exclude_ids={test_round})
  2. Save fold weights to  weights/test/loo/<model>_fold_<N>.pth
  3. Evaluate the fold model on the held-out round
  4. Discard fold weights (or keep, configurable)

This gives uncontaminated generalisation scores — the model has never seen
the test round during training.

Weights layout after a full LOO run:
  weights/
  ├── prod/                     ← trained on ALL rounds (live deployment)
  │   └── convcnp_optionC.pth
  └── test/
      ├── convcnp_optionC.pth   ← quick sanity-check weights (5 epochs)
      └── loo/                  ← one file per fold (true held-out)
          ├── convcnp_optionC_fold_01.pth
          ├── convcnp_optionC_fold_02.pth
          └── ...

Usage:
    from tests.benchmark.loo_evaluator import LOOEvaluator, LOOConfig
    from tests.sim_env.data_loader import DataLoader

    loader = DataLoader().load()
    cfg    = LOOConfig(model_type="optionC", epochs_per_fold=20)
    ev     = LOOEvaluator(loader)
    result = ev.run(cfg)
    ev.print_report(result)
"""

import sys
import os
import time
import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

_AI_ROOT = str(Path(__file__).parent.parent.parent)
if _AI_ROOT not in sys.path:
    sys.path.insert(0, _AI_ROOT)

from tests.sim_env.data_loader import DataLoader, RoundData, SeedData
from tests.sim_env.api_simulator import SimulatedAPI
from tests.sim_env.scoring import score_prediction
from tests.benchmark.model_evaluator import load_prediction_fn, ModelConfig


# ─── Configuration ────────────────────────────────────────────────────────────

@dataclass
class LOOConfig:
    model_type:      str   = "optionC"    # "optionA", "optionC", "optionCPlus", "yolo"
    epochs_per_fold: int   = 20           # training epochs for each LOO fold
    batch_size:      int   = 4
    lr:              float = 1e-3
    budget_per_seed: int   = 10           # viewport queries at evaluation time
    sim_mode:        str   = "sample"     # "sample" or "argmax"
    rng_seed:        int   = 42
    keep_fold_weights: bool = True        # save each fold's weights to disk
    data_dir:        str   = "data/raw"
    query_strategy:  str   = "original"  # "original" or "optimized"

    @property
    def model_name(self) -> str:
        return {
            "optionA":              "Option A",
            "optionC":              "Option C (standard)",
            "optionCPlus":          "OptionCPlus",
            "optionCPlusV2":        "OptionCPlusV2 (standard)",
            "optionC_ptrain":       "Option C (plus-training)",
            "optionCPlusV2_ptrain": "OptionCPlusV2 (plus-training)",
            "optionC_ocean":        "Option C + ocean override",
            "yolo":                 "Yolo (optionC + all tweaks)",
        }.get(self.model_type, self.model_type)

    @property
    def weights_stem(self) -> str:
        return {
            "optionA":              "convcnp_optionA",
            "optionC":              "convcnp_optionC",
            "optionCPlus":          "convcnp_optionCPlus",
            "optionCPlusV2":        "convcnp_optionCPlusV2",
            "optionC_ptrain":       "convcnp_optionC_ptrain",
            "optionCPlusV2_ptrain": "convcnp_optionCPlusV2_ptrain",
            "optionC_ocean":        "convcnp_optionC",  # same weights as optionC
            "yolo":                 "convcnp_yolo",     # own fold weights (different training)
        }.get(self.model_type, self.model_type)

    def fold_weights_path(self, fold_number: int) -> str:
        return f"weights/test/loo/{self.weights_stem}_fold_{fold_number:02d}.pth"


# ─── Train one fold ───────────────────────────────────────────────────────────

def _train_fold(config: LOOConfig, exclude_round_id: str,
                save_path: str) -> float:
    """
    Train model from scratch on all rounds except exclude_round_id.
    Returns best validation KL achieved during training.
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    data_dir    = config.data_dir
    model_type  = config.model_type.lower()

    if model_type == "optiona":
        from training.train_optionA import train_optionA
        train_optionA(
            data_dir=data_dir,
            epochs=config.epochs_per_fold,
            batch_size=config.batch_size,
            lr=config.lr,
            save_path=save_path,
            warm_start=False,               # always from scratch for LOO
            exclude_ids=[exclude_round_id],
        )
    elif model_type == "optionc":
        from training.train_optionC import train_optionC
        train_optionC(
            data_dir=data_dir,
            epochs=config.epochs_per_fold,
            batch_size=config.batch_size,
            lr=config.lr,
            save_path=save_path,
            warm_start=False,
            exclude_ids=[exclude_round_id],
        )
    elif model_type in ("optioncplus", "optionc_plus"):
        from training.train_optionCPlus import train_optionCPlus
        train_optionCPlus(
            data_dir=data_dir,
            epochs=config.epochs_per_fold,
            batch_size=config.batch_size,
            lr=config.lr,
            save_path=save_path,
            warm_start=False,
            exclude_ids=[exclude_round_id],
        )
    elif model_type in ("optioncplusv2", "optionc_plus_v2"):
        from training.train_optionCPlusV2 import train_optionCPlusV2
        train_optionCPlusV2(
            data_dir=data_dir,
            epochs=config.epochs_per_fold,
            batch_size=config.batch_size,
            lr=config.lr,
            save_path=save_path,
            warm_start=False,
            exclude_ids=[exclude_round_id],
        )
    elif model_type == "optionc_ocean":
        # Same training as optionC — ocean override is applied only at eval time
        from training.train_optionC import train_optionC
        train_optionC(
            data_dir=data_dir,
            epochs=config.epochs_per_fold,
            batch_size=config.batch_size,
            lr=config.lr,
            save_path=save_path,
            warm_start=False,
            exclude_ids=[exclude_round_id],
        )
    elif model_type == "yolo":
        # Terrain-aware loss + temperature=0.85 training
        from training.train_yolo import train_yolo
        train_yolo(
            data_dir=data_dir,
            epochs=config.epochs_per_fold,
            batch_size=config.batch_size,
            lr=config.lr,
            save_path=save_path,
            warm_start=False,
            exclude_ids=[exclude_round_id],
        )
    elif model_type == "optionc_ptrain":
        from training.train_optionC_plus import train_optionC_plus
        train_optionC_plus(
            data_dir=data_dir,
            epochs=config.epochs_per_fold,
            batch_size=config.batch_size,
            lr=config.lr,
            save_path=save_path,
            warm_start=False,
            exclude_ids=[exclude_round_id],
        )
    elif model_type == "optioncplusv2_ptrain":
        from training.train_optionCPlusV2_plus import train_optionCPlusV2_plus
        train_optionCPlusV2_plus(
            data_dir=data_dir,
            epochs=config.epochs_per_fold,
            batch_size=config.batch_size,
            lr=config.lr,
            save_path=save_path,
            warm_start=False,
            exclude_ids=[exclude_round_id],
        )
    else:
        raise ValueError(f"Unknown model_type: {config.model_type}")


# ─── Evaluate one fold ────────────────────────────────────────────────────────

def _evaluate_fold(config: LOOConfig, weights_path: str,
                   test_round: RoundData, loader: DataLoader) -> dict:
    """
    Evaluate fold weights on the held-out test round.
    Returns per-seed scores and round mean.
    """
    eval_config = ModelConfig(
        name=config.model_name,
        weights_path=weights_path,
        model_type=config.model_type,
        budget_per_seed=config.budget_per_seed,
        sim_mode=config.sim_mode,
        rng_seed=config.rng_seed,
        query_strategy=config.query_strategy,
    )
    predict_fn = load_prediction_fn(eval_config)

    # Query positions selected by strategy
    if config.query_strategy == "optimized":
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
    rng = np.random.default_rng(config.rng_seed)
    while len(query_coords) < config.budget_per_seed:
        query_coords.append((
            int(rng.integers(0, 26)), int(rng.integers(0, 26))
        ))
    all_coords = query_coords[:config.budget_per_seed]

    api = SimulatedAPI(
        loader,
        active_round_id=test_round.round_id,
        mode=config.sim_mode,
        rng_seed=config.rng_seed,
        budget_per_seed=config.budget_per_seed,
    )

    seed_results = {}
    for sd in test_round.seeds_with_gt:
        si = sd.seed_index
        observations = []
        for x, y in all_coords:
            try:
                result = api._simulate(test_round.round_id, si, x, y, 15, 15)
                observations.append((result, {"x": x, "y": y}))
            except Exception:
                pass

        try:
            pred       = predict_fn(sd, observations)
            score_dict = score_prediction(sd.gt_distribution, pred)
        except Exception as e:
            score_dict = {"score": 0.0, "kl": float("inf")}

        seed_results[si] = {
            "score": score_dict["score"],
            "kl":    score_dict["kl"],
        }

    scores = [v["score"] for v in seed_results.values()]
    return {
        "seed_results": seed_results,
        "mean_score":   float(np.mean(scores)) if scores else 0.0,
        "min_score":    float(np.min(scores))  if scores else 0.0,
    }


# ─── Main LOO Evaluator ───────────────────────────────────────────────────────

class LOOEvaluator:

    def __init__(self, data_loader: DataLoader):
        self.loader = data_loader

    def run(self, config: LOOConfig, verbose: bool = True) -> dict:
        """
        Run the full leave-one-out evaluation.

        For each round with ground truth:
          - train from scratch on all other rounds
          - evaluate on held-out round
          - optionally save fold weights

        Returns a results dict with per-fold and aggregate scores.
        """
        rounds = [r for r in self.loader.rounds if r.seeds_with_gt]
        n      = len(rounds)

        print(f"\n{'='*65}")
        print(f"  True LOO Evaluation — {config.model_name}")
        print(f"  Epochs/fold: {config.epochs_per_fold} | "
              f"Budget: {config.budget_per_seed}q/seed | "
              f"Folds: {n}")
        print(f"  Each fold trains on {n-1} rounds, tests on 1 unseen round.")
        print(f"{'='*65}\n")

        fold_results = []
        t_total = time.time()

        for fold_idx, test_round in enumerate(rounds, start=1):
            n_train = n - 1
            print(f"── Fold {fold_idx:02d}/{n:02d}  "
                  f"test=Round {test_round.round_number:02d}  "
                  f"train={n_train} rounds ──")

            weights_path = config.fold_weights_path(test_round.round_number)

            # ── Train ──────────────────────────────────────────────────────
            t0 = time.time()
            _train_fold(config, test_round.round_id, weights_path)
            train_time = time.time() - t0

            # ── Evaluate ───────────────────────────────────────────────────
            t1 = time.time()
            eval_result = _evaluate_fold(config, weights_path, test_round, self.loader)
            eval_time = time.time() - t1

            fold_results.append({
                "fold":         fold_idx,
                "round_number": test_round.round_number,
                "round_id":     test_round.round_id,
                "weights_path": weights_path,
                "mean_score":   eval_result["mean_score"],
                "min_score":    eval_result["min_score"],
                "seed_results": eval_result["seed_results"],
                "train_time_s": round(train_time, 1),
                "eval_time_s":  round(eval_time, 1),
            })

            per_seed = "  ".join(
                f"s{si}={v['score']:5.1f}"
                for si, v in sorted(eval_result["seed_results"].items())
            )
            print(f"  mean={eval_result['mean_score']:.2f}  "
                  f"min={eval_result['min_score']:.2f}  "
                  f"[{per_seed}]")
            print(f"  train={train_time:.0f}s  eval={eval_time:.1f}s\n")

            if not config.keep_fold_weights:
                try:
                    Path(weights_path).unlink()
                except Exception:
                    pass

        total_time = time.time() - t_total
        all_means  = [f["mean_score"] for f in fold_results]

        result = {
            "model_type":    config.model_type,
            "model_name":    config.model_name,
            "epochs":        config.epochs_per_fold,
            "budget":        config.budget_per_seed,
            "n_folds":       len(fold_results),
            "fold_results":  fold_results,
            "overall_mean":  float(np.mean(all_means)),
            "overall_std":   float(np.std(all_means)),
            "overall_min":   float(np.min(all_means)),
            "overall_max":   float(np.max(all_means)),
            "total_time_s":  round(total_time, 1),
        }

        self.print_report(result)
        return result

    @staticmethod
    def print_report(result: dict):
        print(f"\n{'='*65}")
        print(f"  LOO Report (True Held-Out) — {result['model_name']}")
        print(f"{'='*65}")
        print(f"  Epochs/fold : {result['epochs']}")
        print(f"  Budget      : {result['budget']} queries/seed")
        print(f"  Total time  : {result['total_time_s']:.0f}s")
        print(f"{'─'*65}")
        print(f"  {'Fold':>4}  {'Round':>5}  {'Mean':>8}  {'Min':>8}  Per-Seed Scores")
        print(f"{'─'*65}")
        for f in result["fold_results"]:
            per_seed = "  ".join(
                f"s{si}={v['score']:5.1f}"
                for si, v in sorted(f["seed_results"].items())
            )
            print(f"  {f['fold']:>4}  {f['round_number']:>5}  "
                  f"{f['mean_score']:>8.2f}  {f['min_score']:>8.2f}  {per_seed}")
        print(f"{'─'*65}")
        print(f"  {'':>4}  {'MEAN':>5}  {result['overall_mean']:>8.2f}  "
              f"{'':>8}  "
              f"std={result['overall_std']:.2f}  "
              f"range=[{result['overall_min']:.2f}, {result['overall_max']:.2f}]")
        print(f"{'='*65}\n")

    @staticmethod
    def save_results(result: dict, path: Optional[str] = None):
        if path is None:
            from datetime import datetime
            ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = f"tests/results/loo_{result['model_type']}_{ts}.json"
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"[LOO] Results saved to {path}")
