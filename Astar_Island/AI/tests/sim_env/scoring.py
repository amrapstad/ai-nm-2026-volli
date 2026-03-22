"""
Scoring Engine for the A* Island Test Environment
===================================================
Implements the exact tournament scoring metric used in the live competition.

Tournament scoring (from official rules):
  score = 100 × exp(-3 × KL_entropy_weighted)

where KL_entropy_weighted is:

  KL_ew = Σ_{cells i} H(p_i) × KL(p_i ∥ q_i)
          ─────────────────────────────────────
                 Σ_{cells i} H(p_i)

  H(p_i)        = -Σ_c p_c log(p_c)          (Shannon entropy of GT cell)
  KL(p_i ∥ q_i) = Σ_c p_c log(p_c / q_c)     (KL divergence at cell i)

Intuition:
  - Cells with HIGH GT entropy (uncertain terrain) are weighted MORE.
  - Mountain cells always have 0 GT entropy → zero weight → excluded automatically.
  - A score of 100 means perfect prediction (KL=0).
  - A score of ~37 means KL=0.333 (reasonable baseline).
  - A score of ~05 means KL=1.0  (bad, close to random).

Safe prediction requirements:
  - No zero probabilities (→ infinite KL).
  - Probabilities sum to 1.0 per cell.
  - The live API enforces floor=0.01 before scoring.
"""

import numpy as np
from typing import Optional


# ─── Core Scoring ─────────────────────────────────────────────────────────────

EPS = 1e-8


def entropy_weighted_kl(p: np.ndarray, q: np.ndarray,
                        cell_mask: Optional[np.ndarray] = None) -> float:
    """
    Compute entropy-weighted KL divergence: the exact competition metric.

    Args:
        p:         (H, W, 6) ground-truth probability distribution
        q:         (H, W, 6) predicted probability distribution
        cell_mask: (H, W) float mask — 1=include cell, 0=exclude.
                   If None, all cells are included.

    Returns:
        Scalar float ≥ 0.  Lower is better.
    """
    p = np.clip(p, EPS, 1.0)
    q = np.clip(q, EPS, 1.0)

    H  = -(p * np.log(p)).sum(axis=-1)          # (H, W) entropy of GT
    KL = (p * np.log(p / q)).sum(axis=-1)        # (H, W) per-cell KL

    if cell_mask is not None:
        H  = H  * cell_mask
        KL = KL * cell_mask

    denom = H.sum()
    if denom < EPS:
        return 0.0   # All cells have zero entropy (e.g., fully deterministic map)
    return float((H * KL).sum() / denom)


def tournament_score(p: np.ndarray, q: np.ndarray,
                     cell_mask: Optional[np.ndarray] = None) -> float:
    """
    Convert entropy-weighted KL to the 0-100 tournament score.

    score = 100 × exp(-3 × KL_ew)

    Higher is better. Perfect prediction = 100.
    """
    kl = entropy_weighted_kl(p, q, cell_mask=cell_mask)
    return float(100.0 * np.exp(-3.0 * kl))


def score_prediction(gt: np.ndarray, pred: np.ndarray,
                     apply_floor: bool = True) -> dict:
    """
    Full scoring report for one seed prediction.

    Args:
        gt:          (40, 40, 6) ground-truth distribution
        pred:        (40, 40, 6) predicted distribution (raw, before floor)
        apply_floor: Apply 0.01 floor and renormalize (matches live API behaviour)

    Returns:
        dict with:
          kl              – scalar KL (lower = better)
          score           – tournament score 0-100 (higher = better)
          per_cell_kl     – (40, 40) array of per-cell KL values
          entropy_weights – (40, 40) GT entropy weights
          n_uncertain_cells – cells with H > 0.1 (stochastic, non-trivial)
          n_mountain_cells  – cells where GT class 5 probability > 0.9
    """
    if apply_floor:
        pred = np.maximum(pred, 0.01)
        pred = pred / pred.sum(axis=-1, keepdims=True)

    p = np.clip(gt,   EPS, 1.0)
    q = np.clip(pred, EPS, 1.0)

    H    = -(p * np.log(p)).sum(axis=-1)   # (40, 40)
    KL   = (p * np.log(p / q)).sum(axis=-1)

    denom = H.sum()
    kl_ew = float((H * KL).sum() / max(denom, EPS))
    score = float(100.0 * np.exp(-3.0 * kl_ew))

    n_uncertain = int((H > 0.1).sum())
    n_mountain  = int((gt[:, :, 5] > 0.9).sum())

    return {
        "kl":               kl_ew,
        "score":            score,
        "per_cell_kl":      KL,
        "entropy_weights":  H,
        "n_uncertain_cells": n_uncertain,
        "n_mountain_cells":  n_mountain,
    }


def score_round(gt_seeds: list[np.ndarray],
                pred_seeds: list[np.ndarray],
                apply_floor: bool = True) -> dict:
    """
    Score a full round (all 5 seeds).

    Args:
        gt_seeds:   list of (40,40,6) GT distributions  (up to 5)
        pred_seeds: list of (40,40,6) predictions        (same length)

    Returns:
        dict with:
          seed_scores  – list of per-seed tournament scores
          mean_score   – arithmetic mean across seeds
          min_score    – worst seed
          seed_kls     – list of per-seed KL divergences
    """
    assert len(gt_seeds) == len(pred_seeds), "GT and pred lists must be same length"
    seed_results = []
    for gt, pred in zip(gt_seeds, pred_seeds):
        seed_results.append(score_prediction(gt, pred, apply_floor=apply_floor))

    seed_scores = [r["score"] for r in seed_results]
    seed_kls    = [r["kl"]    for r in seed_results]

    return {
        "seed_scores":    seed_scores,
        "mean_score":     float(np.mean(seed_scores)),
        "min_score":      float(np.min(seed_scores)),
        "seed_kls":       seed_kls,
        "mean_kl":        float(np.mean(seed_kls)),
        "seed_details":   seed_results,
    }


# ─── Baseline Predictions ─────────────────────────────────────────────────────

# Historical marginal class frequencies from analysing all 17 stored rounds
# (Empty ~63%, Settlement ~5%, Ruin ~1%, Variant ~1%, Forest ~22%, Mountain ~8%)
MARGINAL_PRIOR = np.array([0.63, 0.05, 0.01, 0.01, 0.22, 0.08], dtype=np.float32)

# Floor-only "safe" prior (as used in agent.py)
AGENT_PRIOR = np.array([0.75, 0.05, 0.01, 0.01, 0.17, 0.01], dtype=np.float32)


def marginal_prediction(shape=(40, 40, 6),
                        prior: np.ndarray = MARGINAL_PRIOR) -> np.ndarray:
    """Flat marginal prior — no spatial information. Baseline lower-bound."""
    pred = np.tile(prior, (shape[0], shape[1], 1)).astype(np.float32)
    return pred / pred.sum(axis=-1, keepdims=True)


def initial_grid_prediction(init_grid: np.ndarray,
                             smoothing: float = 0.1) -> np.ndarray:
    """
    Use the initial terrain map as a prediction with soft label smoothing.

    Strategy: terrain that exists at year 0 is a strong prior for year 50,
    especially for mountains (deterministic) and ocean.
    smoothing: fraction of probability mass redistributed uniformly across classes.
    """
    from tests.sim_env.scoring import class_map_to_distribution
    # Convert initial grid to one-hot
    one_hot = class_map_to_distribution(init_grid, mode="one_hot")  # (40,40,6)
    # Apply label smoothing: blend with uniform distribution
    uniform = np.ones((40, 40, 6), dtype=np.float32) / 6.0
    pred = (1.0 - smoothing) * one_hot + smoothing * uniform
    return (pred / pred.sum(axis=-1, keepdims=True)).astype(np.float32)


def class_map_to_distribution(grid: np.ndarray,
                               mode: str = "one_hot") -> np.ndarray:
    """
    Convert (40, 40) integer terrain-class map to (40, 40, 6) distribution.

    mode="one_hot": hard one-hot encoding
    mode="smooth":  light label smoothing applied

    Terrain ID → class mapping (same as one_hot_encode in utils.py):
      0, 10, 11 → class 0 (Empty)
      1 → class 1 (Settlement)
      2 → class 2 (Ruin)
      3 → class 3 (SettlementVariant)
      4 → class 4 (Forest)
      5 → class 5 (Mountain)
    """
    grid = np.array(grid, dtype=np.int32)
    remapped = grid.copy()
    remapped[grid == 10] = 0
    remapped[grid == 11] = 0

    H, W = remapped.shape
    dist = np.zeros((H, W, 6), dtype=np.float32)
    for c in range(6):
        dist[:, :, c] = (remapped == c).astype(np.float32)

    if mode == "smooth":
        eps = 0.01
        dist = dist * (1.0 - eps * 5) + eps
    return dist / dist.sum(axis=-1, keepdims=True)


# ─── Analysis Utilities ───────────────────────────────────────────────────────

def compute_dataset_statistics(gt_distributions: list[np.ndarray]) -> dict:
    """
    Compute statistics over a dataset of GT distributions.
    Helps understand class frequencies and uncertainty distribution.

    Args:
        gt_distributions: list of (40, 40, 6) arrays

    Returns:
        dict with class_frequencies, mean_entropy, entropy_percentiles, etc.
    """
    all_gt = np.stack(gt_distributions, axis=0)  # (N, 40, 40, 6)
    N = len(all_gt)

    # Per-class marginal frequencies (mean GT probability)
    class_freq = all_gt.mean(axis=(0, 1, 2))  # (6,)

    # Per-cell entropy
    p_clipped = np.clip(all_gt, EPS, 1.0)
    entropy = -(p_clipped * np.log(p_clipped)).sum(axis=-1)  # (N, 40, 40)

    # Dominant class per cell (argmax)
    dominant = all_gt.argmax(axis=-1)  # (N, 40, 40)

    return {
        "n_rounds": N,
        "class_frequencies": class_freq,
        "class_names": ["Empty", "Settlement", "Ruin", "Variant", "Forest", "Mountain"],
        "mean_entropy": float(entropy.mean()),
        "entropy_percentiles": {
            "p25": float(np.percentile(entropy, 25)),
            "p50": float(np.percentile(entropy, 50)),
            "p75": float(np.percentile(entropy, 75)),
            "p95": float(np.percentile(entropy, 95)),
        },
        "pct_deterministic_cells": float((entropy < 0.01).mean()),  # effectively 0 entropy
        "pct_uncertain_cells": float((entropy > 0.5).mean()),
        "dominant_class_frequencies": {
            c: float((dominant == c).mean())
            for c in range(6)
        },
    }


def compare_predictions(gt: np.ndarray,
                        predictions: dict[str, np.ndarray]) -> dict:
    """
    Compare multiple predictions against the same GT distribution.

    Args:
        gt:          (40, 40, 6) ground truth
        predictions: dict of name → (40, 40, 6) prediction

    Returns:
        dict of name → score_dict, sorted by score descending
    """
    results = {}
    for name, pred in predictions.items():
        results[name] = score_prediction(gt, pred)
    return dict(sorted(results.items(), key=lambda x: -x[1]["score"]))
