"""
OptionCPlus Model
=================
Extends Option C with four targeted improvements:

1. Settlement DENSITY feature (Gaussian kernel, sigma=3) replaces nearest-distance.
   Captures expansion pressure — a cell surrounded by many settlements is under
   far greater conversion pressure than a cell equidistant from one settlement.

2. Mechanic features computed from partially-revealed year-50 map.
   Viewport observations show actual year-50 terrain. Forest/settlement features
   built from the composite (observed year-50 + unobserved init) are more accurate
   than features built from year-0 alone.

3. Optional prebuilt_canvas input for cross-seed aggregated viewport.
   When all 5 seeds' viewports are aggregated before inference, the model receives
   a soft probability canvas rather than a single noisy sample per seed.

Architecture: identical 7-layer CNN, 21 input channels (same as Option C).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter


# ─── Utility: build partial year-50 map from viewport observations ─────────────

def build_observed_map(init_grid, observations):
    """
    Overlays viewport (year-50) observations onto the initial map.
    Returns (40,40) int array where:
      >= 0  : year-50 terrain at this cell (from viewport)
        -1  : unobserved (use init_grid value downstream)
    """
    observed = np.full_like(np.array(init_grid), -1)
    for obs in observations:
        vp = obs["viewport"]
        x, y, w, h = vp["x"], vp["y"], vp["w"], vp["h"]
        grid = obs["result"].get("grid", [])
        if not grid:
            continue
        grid = np.array(grid)
        for row in range(min(h, grid.shape[0])):
            for col in range(min(w, grid.shape[1])):
                mr, mc = y + row, x + col
                if mr < 40 and mc < 40:
                    observed[mr, mc] = int(grid[row, col])
    return observed


# ─── Mechanic feature computation ──────────────────────────────────────────────

def compute_mechanic_features_plus(init_grid, observed_map=None):
    """
    Compute 3 mechanic features from a composite of initial + observed year-50 map.

    Args:
        init_grid:    (40,40) int — initial terrain (year 0)
        observed_map: (40,40) int — year-50 terrain where observed, -1 elsewhere.
                      If None, falls back to init_grid only.

    Returns:
        (40,40,3) float32:
          [:,:,0] coastal_distance   — distance to Ocean (terrain 10), from init (static)
          [:,:,1] adjacent_forests   — fraction of 8 neighbours that are Forest,
                                       computed on the composite map
          [:,:,2] settlement_density — Gaussian-smoothed settlement presence (sigma=3),
                                       computed on the composite map
    """
    init_grid = np.array(init_grid)
    H, W = init_grid.shape
    feats = np.zeros((H, W, 3), dtype=np.float32)

    # Build composite: observed year-50 where available, init elsewhere
    if observed_map is not None:
        observed_map = np.array(observed_map)
        composite = np.where(observed_map >= 0, observed_map, init_grid)
    else:
        composite = init_grid.copy()

    # Channel 0: coastal distance — ocean is static, compute from init
    ocean_mask = (init_grid == 10)
    if ocean_mask.any():
        dist = distance_transform_edt(~ocean_mask).astype(np.float32)
        feats[:, :, 0] = dist / (dist.max() + 1e-6)
    else:
        feats[:, :, 0] = 1.0  # no ocean → all cells maximally far from coast

    # Channel 1: adjacent forest fraction — from composite map
    forest_mask = (composite == 4).astype(np.float32)
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            if dr == 0 and dc == 0:
                continue
            feats[:, :, 1] += np.roll(np.roll(forest_mask, dr, axis=0), dc, axis=1)
    feats[:, :, 1] /= 8.0

    # Channel 2: settlement density — Gaussian kernel (sigma=3) on composite map.
    # Captures expansion pressure: cells surrounded by many settlements score high.
    settle_mask = np.isin(composite, [1, 3]).astype(np.float32)  # Settlement + Ruin
    density = gaussian_filter(settle_mask, sigma=3.0)
    d_max = density.max()
    feats[:, :, 2] = density / d_max if d_max > 1e-6 else density

    return feats


# ─── Model ─────────────────────────────────────────────────────────────────────

class ConvCNP_Plus(nn.Module):
    """
    OptionCPlus: identical 7-layer CNN to Option C (21 input channels) with two
    additional forward-pass capabilities:

    - prebuilt_canvas / prebuilt_mask: accepts a cross-seed aggregated viewport
      canvas directly, bypassing per-patch accumulation. At training this is the
      probability-weighted canvas averaged across all 5 seeds. At inference it
      enables cross-seed aggregation before predicting any individual seed.

    - When prebuilt_canvas is None, falls back to per-patch accumulation
      (identical to Option C behaviour).
    """

    def __init__(self, num_classes=6):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(21, 64, 3, padding=1),    # 21 = 6 init + 11 viewport + 1 mask + 3 mech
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
            nn.Conv2d(64, num_classes, 3, padding=1),
        )

    def forward(self, x_map, context_patches=None, context_pos=None,
                context_mask=None, mechanic_features=None,
                prebuilt_canvas=None, prebuilt_mask=None, temperature=1.0):
        """
        x_map:            (B,  6, 40, 40)  initial terrain one-hot
        context_patches:  (B, N, 11, 15, 15)  per-patch viewports (used if no prebuilt)
        context_pos:      (B, N, 2)
        context_mask:     (B, N)            1=valid, 0=padding
        mechanic_features:(B,  3, 40, 40)   coastal dist, adj forest, settle density
        prebuilt_canvas:  (B, 11, 40, 40)   cross-seed aggregated canvas (optional)
        prebuilt_mask:    (B,  1, 40, 40)   fraction of seeds that observed each cell
        temperature:      float             softmax temperature (1.0 = default)
        """
        B = x_map.size(0)

        if prebuilt_canvas is not None:
            # Cross-seed aggregated canvas provided — use directly
            viewport_canvas = prebuilt_canvas
            viewport_mask = prebuilt_mask if prebuilt_mask is not None else \
                            (prebuilt_canvas.abs().sum(1, keepdim=True) > 0).float()
        else:
            # Build viewport canvas from individual patches
            viewport_canvas = torch.zeros(B, 11, 40, 40, device=x_map.device)
            viewport_mask   = torch.zeros(B,  1, 40, 40, device=x_map.device)
            if context_patches is not None and context_patches.size(1) > 0:
                N = context_patches.size(1)
                for b in range(B):
                    for n in range(N):
                        if context_mask is not None and context_mask[b, n] == 0.0:
                            continue
                        x = int(context_pos[b, n, 0].item())
                        y = int(context_pos[b, n, 1].item())
                        x = max(0, min(x, 40 - 15))
                        y = max(0, min(y, 40 - 15))
                        viewport_canvas[b, :, y:y+15, x:x+15] = context_patches[b, n]
                        viewport_mask[b, 0, y:y+15, x:x+15] = 1.0

        if mechanic_features is None:
            mechanic_features = torch.zeros(B, 3, 40, 40, device=x_map.device)

        # 6 + 11 + 1 + 3 = 21 channels
        in_tensor = torch.cat([x_map, viewport_canvas, viewport_mask,
                                mechanic_features], dim=1)

        logits = self.cnn(in_tensor)
        probs  = F.softmax(logits / temperature, dim=1)
        probs  = (probs * 0.94) + 0.01   # built-in 0.01 floor
        return probs
