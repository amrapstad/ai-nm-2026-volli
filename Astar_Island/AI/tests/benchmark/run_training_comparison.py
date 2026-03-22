"""
Training Approach Comparison
==============================
Runs true LOO evaluation for all 4 model × training combinations:

  Model          Training       Description
  ─────────────  ─────────────  ────────────────────────────────────────────
  OptionC        standard       Current approach (N samples/round)
  OptionC        plus           Cross-seed pairs + obs-subset (N² samples/round)
  OptionCPlusV2  standard       +water_adj feature, same dataset approach
  OptionCPlusV2  plus           +water_adj feature + cross-seed + obs-subset

Each entry trains from scratch on N-1 rounds per fold, scores on the
held-out round. Produces a side-by-side per-round comparison table.

Usage (from Astar_Island/AI/):
    python tests/benchmark/run_training_comparison.py --epochs 80
    python tests/benchmark/run_training_comparison.py --epochs 80 --folds optionC optionC_ptrain
"""

import sys, os, json, argparse
import numpy as np
from pathlib import Path
from datetime import datetime

_AI_ROOT = str(Path(__file__).parent.parent.parent)
if _AI_ROOT not in sys.path:
    sys.path.insert(0, _AI_ROOT)

from tests.sim_env.data_loader import DataLoader
from tests.benchmark.loo_evaluator import LOOEvaluator, LOOConfig


# ─── Comparison table ─────────────────────────────────────────────────────────

def print_comparison(results: dict):
    """Print a side-by-side per-round table for all evaluated variants."""
    if not results:
        return

    names   = list(results.keys())
    n_cols  = len(names)

    # Collect round numbers across all results
    all_rounds = set()
    for r in results.values():
        for fold in r["fold_results"]:
            all_rounds.add(fold["round_number"])
    all_rounds = sorted(all_rounds)

    col_w = 14
    header_sep = "─" * (8 + n_cols * (col_w + 2))

    print(f"\n{'='*80}")
    print(f"  Training Approach Comparison — True LOO")
    print(f"  Epochs/fold: {list(results.values())[0]['epochs']}")
    print(f"{'='*80}")

    # Header
    hdr = f"  {'Round':>5}  "
    for name in names:
        hdr += f"{name[:col_w]:>{col_w}}  "
    print(hdr)
    print(f"  {header_sep}")

    # Per-round rows
    for rnd in all_rounds:
        row = f"  {rnd:>5}  "
        vals = []
        for name in names:
            fold = next(
                (f for f in results[name]["fold_results"] if f["round_number"] == rnd),
                None
            )
            if fold:
                row += f"{fold['mean_score']:>{col_w}.2f}  "
                vals.append(fold["mean_score"])
            else:
                row += f"{'—':>{col_w}}  "
                vals.append(None)

        # Mark best column in this row
        valid = [(i, v) for i, v in enumerate(vals) if v is not None]
        if valid:
            best_i = max(valid, key=lambda x: x[1])[0]
            # Rebuild row with marker on best
            row = f"  {rnd:>5}  "
            for i, name in enumerate(names):
                fold = next(
                    (f for f in results[name]["fold_results"] if f["round_number"] == rnd),
                    None
                )
                if fold:
                    marker = " *" if i == best_i else "  "
                    row += f"{fold['mean_score']:>{col_w}.2f}{marker}"
                else:
                    row += f"{'—':>{col_w}}  "
        print(row)

    print(f"  {header_sep}")

    # Overall summary row
    row = f"  {'MEAN':>5}  "
    for name in names:
        row += f"{results[name]['overall_mean']:>{col_w}.2f}  "
    print(row)

    row = f"  {'STD':>5}  "
    for name in names:
        row += f"{results[name]['overall_std']:>{col_w}.2f}  "
    print(row)

    row = f"  {'MIN':>5}  "
    for name in names:
        row += f"{results[name]['overall_min']:>{col_w}.2f}  "
    print(row)

    print(f"  {header_sep}")

    # Winner summary
    print(f"\n  Winner per metric:")
    means = {n: results[n]["overall_mean"] for n in names}
    best  = max(means, key=means.get)
    print(f"    Best overall mean : {best}  ({means[best]:.2f})")
    for name in names:
        delta = means[name] - means[best] if name != best else 0
        sign  = "+" if delta >= 0 else ""
        print(f"    {name:<30} mean={means[name]:.2f}  ({sign}{delta:.2f} vs best)")

    print(f"\n  * = best score for that round")
    print(f"{'='*80}\n")


# ─── Main ─────────────────────────────────────────────────────────────────────

ALL_VARIANTS = [
    ("optionC",              "Option C standard"),
    ("optionC_ocean",        "Option C + ocean override"),
    ("optionC_ptrain",       "Option C plus-train"),
    ("optionCPlusV2",        "OptionCPlusV2 standard"),
    ("optionCPlusV2_ptrain", "OptionCPlusV2 plus-train"),
    ("yolo",                 "Yolo (all tweaks)"),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",  type=int, default=80,
                   help="Epochs per LOO fold (default 80)")
    p.add_argument("--budget",  type=int, default=10,
                   help="Viewport budget per seed at evaluation (default 10)")
    p.add_argument("--folds",   nargs="+",
                   choices=[v[0] for v in ALL_VARIANTS],
                   default=None,
                   help="Subset of variants to run (default: all 4)")
    p.add_argument("--save",    action="store_true",
                   help="Save individual LOO result JSON files")
    p.add_argument("--data",    default="data/raw")
    args = p.parse_args()

    variants = ALL_VARIANTS if args.folds is None else [
        v for v in ALL_VARIANTS if v[0] in args.folds
    ]

    print(f"\n[Comparison] Loading data from {args.data}...")
    loader = DataLoader(data_dir=args.data).load()
    print(f"[Comparison] {len(loader.rounds)} rounds loaded.")

    print(f"\n[Comparison] Will run {len(variants)} variant(s) × "
          f"{sum(1 for r in loader.rounds if r.seeds_with_gt)} folds "
          f"@ {args.epochs} epochs each.\n")

    results = {}
    ev = LOOEvaluator(loader)

    for model_type, label in variants:
        print(f"\n{'#'*70}")
        print(f"#  Variant: {label}  ({model_type})")
        print(f"{'#'*70}")

        config = LOOConfig(
            model_type=model_type,
            epochs_per_fold=args.epochs,
            budget_per_seed=args.budget,
            data_dir=args.data,
        )
        result = ev.run(config)
        results[label] = result

        if args.save:
            ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = f"tests/results/loo_{model_type}_{args.epochs}ep_{ts}.json"
            ev.save_results(result, path)

    # Side-by-side comparison
    print_comparison(results)

    # Save combined comparison JSON
    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    outpath = Path(f"tests/results/comparison_training_{args.epochs}ep_{ts}.json")
    outpath.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        label: {
            "model_type":   r["model_type"],
            "overall_mean": r["overall_mean"],
            "overall_std":  r["overall_std"],
            "overall_min":  r["overall_min"],
            "overall_max":  r["overall_max"],
            "epochs":       r["epochs"],
            "per_round":    {
                f["round_number"]: f["mean_score"]
                for f in r["fold_results"]
            },
        }
        for label, r in results.items()
    }
    with open(outpath, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Comparison] Summary saved to {outpath}")


if __name__ == "__main__":
    main()
