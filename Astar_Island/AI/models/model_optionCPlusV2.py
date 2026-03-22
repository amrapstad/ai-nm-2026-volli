"""
OptionCPlusV2 Model
====================
Targeted improvements over Option C based on empirical analysis:

1. is_water_adjacent feature (4th mechanic channel):
   Binary flag — 1 if any of the 8 neighbours in the initial terrain is Ocean
   (terrain 10), 0 otherwise. Computed via morphological dilation, so fjord-
   adjacent land cells receive the same signal as edge-coast cells. This removes
   the spatial edge-bias that made Option C predict ports at map edges instead of
   in fjords.

2. Architecture: identical 7-layer dilated CNN, first conv is 22→64 instead of
   21→64 (one extra mechanic channel). All other weights are identical in shape
   to Option C — the only structural difference is the first conv layer.

Input channels (22 total):
  0-5:   initial map one-hot (6 classes)
  6-16:  viewport canvas (11 channels)
  17:    viewport mask (1 channel)
  18:    coastal_distance       — distance to Ocean, normalised [0,1]
  19:    adjacent_forest_frac   — fraction of 8 neighbours that are Forest
  20:    settlement_dist        — distance to nearest Settlement/Ruin
  21:    is_water_adjacent      — NEW: binary, 1 if any neighbour is Ocean

Post-processing (applied at inference, not baked into the model):
  - Port viewport override:  if a viewport cell shows terrain 2 (Port),
    hard-set that cell's prediction to port=0.55, distributed remainder
    proportional to marginal prior.
  - Ruin calibration bias:   add +0.015 to ruin channel everywhere, renormalise.
  These are applied in model_evaluator.py and agent.py, not here.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_dilation


# ─── Mechanic Feature Computation ─────────────────────────────────────────────

def compute_mechanic_features_v2(init_grid: np.ndarray) -> np.ndarray:
    """
    Given the initial terrain grid (40x40 int array), returns a (40,40,4)
    float32 array of normalised mechanic features:

      [:,:,0] coastal_distance   — Euclidean distance to Ocean (terrain 10), [0,1]
      [:,:,1] adjacent_forests   — fraction of 8 neighbours that are Forest (4), [0,1]
      [:,:,2] settlement_dist    — distance to nearest Settlement (1) or Ruin (3), [0,1]
      [:,:,3] is_water_adjacent  — binary: 1 if any of 8 neighbours is Ocean, else 0
    """
    H, W = init_grid.shape
    feats = np.zeros((H, W, 4), dtype=np.float32)

    ocean_mask = (init_grid == 10)

    # Feature 0: coastal distance — Euclidean distance to Ocean cells
    if ocean_mask.any():
        dist = distance_transform_edt(~ocean_mask).astype(np.float32)
        feats[:, :, 0] = dist / (dist.max() + 1e-6)
    else:
        feats[:, :, 0] = 1.0

    # Feature 1: adjacent forest fraction (8-neighbourhood)
    forest_mask = (init_grid == 4).astype(np.float32)
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            if dr == 0 and dc == 0:
                continue
            shifted = np.roll(np.roll(forest_mask, dr, axis=0), dc, axis=1)
            feats[:, :, 1] += shifted
    feats[:, :, 1] /= 8.0

    # Feature 2: distance to nearest Settlement or Ruin
    settle_mask = np.isin(init_grid, [1, 3])
    if settle_mask.any():
        dist = distance_transform_edt(~settle_mask).astype(np.float32)
        feats[:, :, 2] = dist / (dist.max() + 1e-6)
    else:
        feats[:, :, 2] = 1.0

    # Feature 3: is_water_adjacent — any of 8 neighbours is Ocean
    # Use morphological dilation (3×3 kernel) to mark all cells touching ocean.
    # This treats fjord-adjacent land cells identically to edge-coast cells,
    # removing the spatial edge-bias in coastal_distance.
    if ocean_mask.any():
        dilated = binary_dilation(ocean_mask, structure=np.ones((3, 3)))
        feats[:, :, 3] = dilated.astype(np.float32)
    # (if no ocean, feature stays 0 everywhere)

    return feats


# ─── Port override distribution ───────────────────────────────────────────────

# When a viewport observes a Port cell (terrain 2), replace prediction with this
# calibrated distribution. 0.55 for port is based on empirical GT analysis:
# max GT port prob = 0.675, mean for high-prob cells = 0.372. A value of 0.55
# reflects "we observed it as a port in one run, most runs likely agree."
# Remaining 0.45 distributed proportional to marginal prior (excl. port).
_MARGINAL_EX_PORT = np.array([0.646, 0.126, 0.000, 0.012, 0.189, 0.019],
                              dtype=np.float32)
_MARGINAL_EX_PORT_SUM = _MARGINAL_EX_PORT.sum()
PORT_OVERRIDE_DIST = np.zeros(6, dtype=np.float32)
PORT_OVERRIDE_DIST[2] = 0.55
PORT_OVERRIDE_DIST += _MARGINAL_EX_PORT / _MARGINAL_EX_PORT_SUM * 0.45
PORT_OVERRIDE_DIST /= PORT_OVERRIDE_DIST.sum()   # ensure exact sum=1

# Ruin calibration: add this to the ruin channel (index 3) before renormalising
RUIN_BIAS = 0.015


# ─── Model ────────────────────────────────────────────────────────────────────

class ConvCNP_V2(nn.Module):
    """
    OptionCPlusV2: Option C with a 4th mechanic channel (is_water_adjacent).
    22-channel input instead of 21. Architecture otherwise identical.
    """

    def __init__(self, num_classes: int = 6):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(22, 64, 3, padding=1),          # 22 = 18 original + 4 mechanic
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, padding=2, dilation=2),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=4, dilation=4),
            nn.ReLU(),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, num_classes, 1),
        )

    def forward(self,
                init_map,
                context_patches=None,
                patch_positions=None,
                context_mask=None,
                mechanic_features=None,
                temperature: float = 1.0):
        """
        Args:
            init_map:           (B, 6, 40, 40)  initial terrain one-hot
            context_patches:    (B, N, 11, 15, 15) viewport patches (or None)
            patch_positions:    (B, N, 2)  (x, y) of each patch top-left
            context_mask:       (B, N)     1=valid patch, 0=padding
            mechanic_features:  (B, 4, 40, 40)  the four mechanic channels
            temperature:        softmax temperature (1.0 = standard)
        Returns:
            (B, 6, 40, 40) probability distribution (softmax, floor 0.01)
        """
        B, _, H, W = init_map.shape
        device = init_map.device

        # Build viewport canvas: splat patches onto a (B,11,40,40) canvas
        canvas = torch.zeros(B, 11, H, W, device=device)
        mask   = torch.zeros(B,  1, H, W, device=device)

        if context_patches is not None and patch_positions is not None:
            N  = context_patches.shape[1]
            cm = context_mask if context_mask is not None \
                 else torch.ones(B, N, device=device)

            for n in range(N):
                valid = cm[:, n]                     # (B,)
                for b in range(B):
                    if valid[b] < 0.5:
                        continue
                    x = int(patch_positions[b, n, 0].item())
                    y = int(patch_positions[b, n, 1].item())
                    ph = context_patches.shape[3]
                    pw = context_patches.shape[4]
                    r1, r2 = y, min(y + ph, H)
                    c1, c2 = x, min(x + pw, W)
                    canvas[b, :, r1:r2, c1:c2] = \
                        context_patches[b, n, :, :r2-r1, :c2-c1]
                    mask[b, 0, r1:r2, c1:c2] = 1.0

        # Assemble full input tensor
        parts = [init_map, canvas, mask]
        if mechanic_features is not None:
            parts.append(mechanic_features)
        else:
            parts.append(torch.zeros(B, 4, H, W, device=device))

        x = torch.cat(parts, dim=1)   # (B, 22, 40, 40)
        logits = self.cnn(x)          # (B, 6, 40, 40)

        # Softmax with built-in 0.01 floor (same as Option C)
        probs = torch.softmax(logits / temperature, dim=1)
        probs = probs * (1 - 6 * 0.01) + 0.01
        return probs
