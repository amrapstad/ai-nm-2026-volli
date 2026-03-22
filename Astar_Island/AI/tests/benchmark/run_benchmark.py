"""
A* Island Benchmark Runner
===========================
Main CLI for running comprehensive model and strategy evaluations.

Usage (from Astar_Island/AI/):
  source venv/bin/activate

  # TRUE leave-one-out: trains from scratch on N-1 rounds, tests on 1 (honest)
  python tests/benchmark/run_benchmark.py --mode loo_true --model optionC --epochs 20

  # Fast LOO using fixed pre-trained weights (contaminated — model saw all rounds)
  python tests/benchmark/run_benchmark.py --mode loo --model optionC_prod

  # Compare query strategies for a specific model
  python tests/benchmark/run_benchmark.py --mode strategy --model optionC

  # Quick sanity check on one round
  python tests/benchmark/run_benchmark.py --mode quick --round 1

  # Score baseline predictors (marginal prior, initial grid)
  python tests/benchmark/run_benchmark.py --mode baselines

  # Find best 5-viewport query subset
  python tests/benchmark/run_benchmark.py --mode best_positions --k 5

  # Full sweep: all models x all strategies
  python tests/benchmark/run_benchmark.py --mode full

Available --model values: optionA, optionC, optionCPlus, optionA_prod, optionC_prod, optionCPlus_prod, all
Available --mode values:  loo_true, loo, strategy, quick, baselines, best_positions, full, dataset
"""

import sys
import os
import json
import time
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime

# ── Path setup ────────────────────────────────────────────────────────────────
_AI_ROOT = str(Path(__file__).parent.parent.parent)
if _AI_ROOT not in sys.path:
    sys.path.insert(0, _AI_ROOT)

from tests.sim_env.data_loader import DataLoader
from tests.sim_env.scoring import (
    score_prediction, compute_dataset_statistics,
    marginal_prediction, initial_grid_prediction, MARGINAL_PRIOR,
)
from tests.benchmark.model_evaluator import (
    ModelEvaluator, ModelConfig, load_prediction_fn,
)
from tests.benchmark.strategy_evaluator import StrategyEvaluator
from tests.benchmark.loo_evaluator import LOOEvaluator, LOOConfig


# ─── Model registry ───────────────────────────────────────────────────────────

MODEL_REGISTRY = {
    # Test weights — lightweight (5 epochs), used for fast benchmarking.
    # Swap to "prod" variants below for final validation before deployment.
    "optionA": ModelConfig(
        name="Option A (ConvCNP base)",
        weights_path="weights/test/convcnp_optionA.pth",
        model_type="optionA",
    ),
    "optionC": ModelConfig(
        name="Option C (ConvCNP + mechanic)",
        weights_path="weights/test/convcnp_optionC.pth",
        model_type="optionC",
    ),
    "optionCPlus": ModelConfig(
        name="OptionCPlus (+ density + masked loss)",
        weights_path="weights/test/convcnp_optionCPlus.pth",
        model_type="optionCPlus",
    ),
    # Production weights — fully trained, used to validate before live deployment.
    "optionA_prod": ModelConfig(
        name="Option A [PROD]",
        weights_path="weights/prod/convcnp_optionA.pth",
        model_type="optionA",
    ),
    "optionC_prod": ModelConfig(
        name="Option C [PROD]",
        weights_path="weights/prod/convcnp_optionC.pth",
        model_type="optionC",
    ),
    "optionCPlus_prod": ModelConfig(
        name="OptionCPlus [PROD]",
        weights_path="weights/prod/convcnp_optionCPlus.pth",
        model_type="optionCPlus",
    ),
    "optionCPlusV2": ModelConfig(
        name="OptionCPlusV2 (+ water_adj + port override + ruin bias)",
        weights_path="weights/test/convcnp_optionCPlusV2.pth",
        model_type="optionCPlusV2",
    ),
    "optionCPlusV2_prod": ModelConfig(
        name="OptionCPlusV2 [PROD]",
        weights_path="weights/prod/convcnp_optionCPlusV2.pth",
        model_type="optionCPlusV2",
    ),
    # Ocean override variant — same weights as optionC, adds ocean→empty override at eval
    "optionC_ocean": ModelConfig(
        name="Option C + ocean override",
        weights_path="weights/prod/convcnp_optionC.pth",
        model_type="optionC_ocean",
    ),
    # Plus-training variants (cross-seed pairs + observation subset)
    "optionC_ptrain": ModelConfig(
        name="Option C (plus-training)",
        weights_path="weights/prod/convcnp_optionC_ptrain.pth",
        model_type="optionC_ptrain",
    ),
    "optionCPlusV2_ptrain": ModelConfig(
        name="OptionCPlusV2 (plus-training)",
        weights_path="weights/prod/convcnp_optionCPlusV2_ptrain.pth",
        model_type="optionCPlusV2_ptrain",
    ),
}


# ─── Mode: dataset ────────────────────────────────────────────────────────────

def run_dataset_summary(loader: DataLoader):
    """Print detailed dataset statistics."""
    print(loader.summary())
    print()

    # Compute GT distribution statistics
    all_gt = []
    for rd in loader.rounds:
        for sd in rd.seeds_with_gt:
            all_gt.append(sd.gt_distribution)

    if all_gt:
        stats = compute_dataset_statistics(all_gt)
        print("Ground Truth Distribution Statistics")
        print("─" * 45)
        print(f"  Rounds analysed         : {stats['n_rounds']}")
        print(f"  Mean cell entropy       : {stats['mean_entropy']:.4f}")
        print(f"  Pct deterministic cells : {stats['pct_deterministic_cells']*100:.1f}%")
        print(f"  Pct uncertain cells (H>0.5): {stats['pct_uncertain_cells']*100:.1f}%")
        print()
        print(f"  Class Frequencies (GT marginals):")
        for i, (name, freq) in enumerate(zip(stats["class_names"],
                                              stats["class_frequencies"])):
            print(f"    Class {i} {name:<14}: {freq*100:.2f}%")
        print()
        print(f"  Entropy percentiles:")
        for pct, val in stats["entropy_percentiles"].items():
            print(f"    {pct}: {val:.4f}")
        print()

        # Compute baseline scores across all rounds
        print("Baseline Model Scores (no viewport observations)")
        print("─" * 45)
        marginal_scores, init_scores = [], []
        for rd in loader.rounds:
            for sd in rd.seeds_with_gt:
                mp = marginal_prediction()
                ig = initial_grid_prediction(sd.init_grid)
                marginal_scores.append(score_prediction(sd.gt_distribution, mp)["score"])
                init_scores.append(score_prediction(sd.gt_distribution, ig)["score"])

        print(f"  Marginal prior : "
              f"mean={np.mean(marginal_scores):.2f}  "
              f"std={np.std(marginal_scores):.2f}  "
              f"min={np.min(marginal_scores):.2f}")
        print(f"  Initial grid   : "
              f"mean={np.mean(init_scores):.2f}  "
              f"std={np.std(init_scores):.2f}  "
              f"min={np.min(init_scores):.2f}")


# ─── Mode: loo_true ──────────────────────────────────────────────────────────

def run_loo_true(loader: DataLoader, model_key: str = "optionC",
                 epochs: int = 20, budget: int = 10,
                 save_results: bool = True):
    """
    True LOO: for each round, train from scratch on all other rounds,
    then evaluate on the held-out round.
    Fold weights saved under weights/test/loo/.
    """
    # Resolve model_type from key (strip _prod suffix if present)
    model_type = model_key.replace("_prod", "")

    config = LOOConfig(
        model_type=model_type,
        epochs_per_fold=epochs,
        budget_per_seed=budget,
    )
    ev     = LOOEvaluator(loader)
    result = ev.run(config)

    if save_results:
        ev.save_results(result)
    return result


# ─── Mode: baselines ─────────────────────────────────────────────────────────

def run_baselines(loader: DataLoader):
    """Evaluate all non-model baselines across all rounds."""
    print("\n" + "=" * 60)
    print("  Baseline Evaluation (no ML model)")
    print("=" * 60)

    rounds = [r for r in loader.rounds if r.seeds_with_gt]
    evaluator = ModelEvaluator(loader)

    all_marginal, all_init = [], []
    print(f"\n  {'Round':>5}  {'Marginal':>10}  {'InitGrid':>10}")
    print("  " + "─" * 35)

    for rd in rounds:
        b = evaluator.evaluate_baselines(rd)
        m_score = b.get("marginal_prior", 0.0)
        i_score = b.get("initial_grid",   0.0)
        all_marginal.append(m_score)
        all_init.append(i_score)
        print(f"  {rd.round_number:>5}  {m_score:>10.2f}  {i_score:>10.2f}")

    print("  " + "─" * 35)
    print(f"  {'MEAN':>5}  {np.mean(all_marginal):>10.2f}  {np.mean(all_init):>10.2f}")
    print(f"  {'STD':>5}  {np.std(all_marginal):>10.2f}  {np.std(all_init):>10.2f}")
    print()


# ─── Mode: quick ─────────────────────────────────────────────────────────────

def run_quick(loader: DataLoader, model_key: str = "optionC",
              round_number: int = 1, budget: int = 10):
    """Fast sanity check: one model × one round."""
    config = MODEL_REGISTRY[model_key]
    config.budget_per_seed = budget

    rounds_with_gt = [r for r in loader.rounds if r.seeds_with_gt]
    if round_number > len(rounds_with_gt):
        print(f"Round {round_number} not available. Using round 1.")
        round_number = 1
    test_round = rounds_with_gt[round_number - 1]

    print(f"\n[Quick] Model={config.name}  Round={test_round.round_number}  "
          f"Budget={budget}")

    evaluator = ModelEvaluator(loader)
    result = evaluator.evaluate_round(config, test_round, verbose=True)

    print(f"\n  Round {result['round_number']} → "
          f"mean={result['mean_score']:.2f}  min={result['min_score']:.2f}")

    # Also show baselines
    baselines = evaluator.evaluate_baselines(test_round)
    print(f"  Marginal prior baseline: {baselines.get('marginal_prior', 0):.2f}")
    print(f"  Initial grid baseline:   {baselines.get('initial_grid', 0):.2f}")
    print(f"  Model improvement over marginal: "
          f"{result['mean_score'] - baselines.get('marginal_prior', 0):+.2f}")


# ─── Mode: loo ────────────────────────────────────────────────────────────────

def run_loo(loader: DataLoader, model_keys: list[str] = None,
            budget: int = 10, save_results: bool = True):
    """Full leave-one-out evaluation."""
    if model_keys is None:
        model_keys = ["optionC"]

    evaluator = ModelEvaluator(loader)
    all_loo_results = []

    for key in model_keys:
        config = deepcopy(MODEL_REGISTRY[key])
        config.budget_per_seed = budget

        loo = evaluator.evaluate_loo(config, verbose=True)
        all_loo_results.append(loo)
        ModelEvaluator.print_report(loo)

    if len(all_loo_results) > 1:
        ModelEvaluator.compare_models(all_loo_results)

    if save_results:
        _save_results("loo", all_loo_results)

    return all_loo_results


# ─── Mode: strategy ───────────────────────────────────────────────────────────

def run_strategy(loader: DataLoader, model_key: str = "optionC",
                 max_budget: int = 15, save_results: bool = True):
    """Compare viewport query strategies."""
    config = deepcopy(MODEL_REGISTRY[model_key])
    config.budget_per_seed = max_budget

    evaluator = StrategyEvaluator(loader, config)
    results = evaluator.compare_all_strategies(max_budget=max_budget, verbose=True)

    evaluator.print_comparison_table(results, budget=10)

    # Marginal value analysis for the best strategy
    best_strategy = max(results, key=lambda k: results[k]["final_score"])
    print(f"\nMarginal value analysis for best strategy: {best_strategy}")
    mv = evaluator.marginal_value_analysis(best_strategy, max_budget=max_budget)
    print(f"  Score curve: {[f'{s:.1f}' for s in mv['score_curve']]}")
    print(f"  Marginal gains: {[f'{g:.1f}' for g in mv['marginal_gains']]}")
    print(f"  Optimal budget (elbow): {mv['optimal_budget']} queries")
    print(f"  Total gain (0→{max_budget}): {mv['total_gain']:.2f} score points")

    if save_results:
        serialisable = {}
        for k, v in results.items():
            sv = {kk: (vv.tolist() if hasattr(vv, "tolist") else vv)
                  for kk, vv in v.items()}
            serialisable[k] = sv
        _save_results("strategy", {"model": model_key, "results": serialisable})

    return results


# ─── Mode: best_positions ─────────────────────────────────────────────────────

def run_best_positions(loader: DataLoader, model_key: str = "optionC", k: int = 5):
    """Find the optimal k-viewport query set."""
    config = deepcopy(MODEL_REGISTRY[model_key])
    evaluator = StrategyEvaluator(loader, config)

    print(f"\nSearching for best {k} viewport positions...")
    result = evaluator.find_best_k_positions(k=k)

    print(f"\n  Best {k} positions (score={result['best_score']:.2f}):")
    for pos in result["best_positions"]:
        print(f"    {pos}")
    print(f"\n  Top 5 subsets found:")
    for i, (score, positions) in enumerate(result["top10"][:5]):
        print(f"    {i+1}. score={score:.2f}  positions={positions}")
    print(f"\n  Evaluated {result['n_evaluated']} subsets.")


# ─── Mode: full ───────────────────────────────────────────────────────────────

def run_full(loader: DataLoader, budget: int = 10):
    """Full sweep: all models × LOO + strategy comparison."""
    print("\n" + "=" * 70)
    print("  FULL BENCHMARK SWEEP")
    print("  All models × Leave-One-Out × Strategy comparison")
    print("=" * 70)

    # 1. Dataset summary
    run_dataset_summary(loader)

    # 2. Baselines
    run_baselines(loader)

    # 3. LOO for all models
    all_model_keys = [k for k in MODEL_REGISTRY
                      if Path(_AI_ROOT, MODEL_REGISTRY[k].weights_path).exists()]
    print(f"\nModels with weights available: {all_model_keys}")
    loo_results = run_loo(loader, model_keys=all_model_keys, budget=budget)

    # 4. Strategy comparison for best model
    best_model = max(loo_results, key=lambda r: r["overall_mean"])
    best_key = next(k for k, v in MODEL_REGISTRY.items()
                    if v.name == best_model["model_name"])
    print(f"\nBest model: {best_model['model_name']} "
          f"(mean={best_model['overall_mean']:.2f})")
    run_strategy(loader, model_key=best_key, max_budget=budget + 5)


# ─── Results persistence ──────────────────────────────────────────────────────

def _save_results(mode: str, data):
    results_dir = Path(_AI_ROOT) / "tests" / "results"
    results_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = results_dir / f"{mode}_{ts}.json"
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=lambda x: x.tolist()
                  if hasattr(x, "tolist") else str(x))
    print(f"\n[Results saved to {path}]")


def deepcopy(obj):
    """Simple deep-copy for ModelConfig dataclass."""
    import copy
    return copy.deepcopy(obj)


# ─── CLI entry point ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="A* Island Benchmark Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--mode", default="quick",
                        choices=["loo_true", "loo", "strategy", "quick",
                                 "baselines", "best_positions", "full", "dataset"],
                        help="Evaluation mode")
    parser.add_argument("--model", default="optionC",
                        choices=list(MODEL_REGISTRY.keys()) + ["all"],
                        help="Model to evaluate")
    parser.add_argument("--budget", type=int, default=10,
                        help="Viewport queries per seed (default=10)")
    parser.add_argument("--round", type=int, default=1, dest="round_number",
                        help="Round number for quick mode (1-indexed)")
    parser.add_argument("--k", type=int, default=5,
                        help="k for best_positions mode")
    parser.add_argument("--epochs", type=int, default=20,
                        help="Epochs per LOO fold for loo_true mode")
    parser.add_argument("--data-dir", default=None,
                        help="Override path to data/raw directory")
    parser.add_argument("--sim-mode", default="sample",
                        choices=["sample", "argmax"],
                        help="Viewport simulation mode")
    parser.add_argument("--no-save", action="store_true",
                        help="Do not save results to tests/results/")
    args = parser.parse_args()

    # ── Load data ─────────────────────────────────────────────────────────────
    print(f"\n[Benchmark] Loading dataset...")
    t0 = time.time()
    loader = DataLoader(data_dir=args.data_dir).load()
    print(f"[Benchmark] Loaded {len(loader.rounds)} rounds in {time.time()-t0:.1f}s")

    # Apply sim_mode to all model configs
    for cfg in MODEL_REGISTRY.values():
        cfg.sim_mode = args.sim_mode

    # ── Dispatch ──────────────────────────────────────────────────────────────
    save = not args.no_save

    if args.mode == "loo_true":
        run_loo_true(loader, model_key=args.model,
                     epochs=args.epochs, budget=args.budget,
                     save_results=save)

    elif args.mode == "dataset":
        run_dataset_summary(loader)

    elif args.mode == "baselines":
        run_baselines(loader)

    elif args.mode == "quick":
        run_quick(loader, model_key=args.model,
                  round_number=args.round_number,
                  budget=args.budget)

    elif args.mode == "loo":
        model_keys = list(MODEL_REGISTRY.keys()) if args.model == "all" else [args.model]
        run_loo(loader, model_keys=model_keys,
                budget=args.budget, save_results=save)

    elif args.mode == "strategy":
        run_strategy(loader, model_key=args.model,
                     max_budget=args.budget + 5, save_results=save)

    elif args.mode == "best_positions":
        run_best_positions(loader, model_key=args.model, k=args.k)

    elif args.mode == "full":
        run_full(loader, budget=args.budget)

    print("\n[Benchmark] Done.")


if __name__ == "__main__":
    main()
