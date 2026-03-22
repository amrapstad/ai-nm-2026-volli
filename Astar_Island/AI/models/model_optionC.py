"""
Option C Model: Original ConvCNP + Mechanic-Aware Input Features.

Changes from model.py:
- Input channels: 21 instead of 18
  - Channels 0-5:  initial map (6-class one-hot)  — same as original
  - Channels 6-16: viewport canvas (11)            — same as original
  - Channel 17:    viewport mask (1)               — same as original
  - Channel 18:    coastal distance map            — NEW: normalised [0,1]
  - Channel 19:    adjacent forest count map       — NEW: normalised [0,1]
  - Channel 20:    nearest settlement distance map — NEW: normalised [0,1]

- Architecture: identical 7-layer CNN, just first conv is 21→64 instead of 18→64
- Same built-in 0.01 floor on outputs

The three mechanic features encode the game rules directly:
  Coastal distance   → low = can develop Port
  Adjacent forests   → high = Settlement more likely to persist/grow
  Settlement dist    → low = Ruin/Plains likely to be reclaimed
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt


# ─── Mechanic Feature Computation ────────────────────────────────────────────

def compute_mechanic_features(init_grid: np.ndarray) -> np.ndarray:
    """
    Given the initial terrain grid (40x40 int array), returns a (40,40,3) float32
    array of normalised mechanic features:
      [:,:,0] coastal_distance  — distance to Ocean (terrain 10), normalised 0-1
      [:,:,1] adjacent_forests  — fraction of 8 neighbours that are Forest (4), 0-1
      [:,:,2] settlement_dist   — distance to nearest Settlement/Ruin (1 or 3), 0-1
    """
    H, W = init_grid.shape
    feats = np.zeros((H, W, 3), dtype=np.float32)

    # Feature 0: coastal distance — distance to Ocean cells
    ocean_mask = (init_grid == 10)
    if ocean_mask.any():
        dist = distance_transform_edt(~ocean_mask).astype(np.float32)
        feats[:, :, 0] = dist / (dist.max() + 1e-6)
    else:
        feats[:, :, 0] = 1.0  # no ocean → all far from coast

    # Feature 1: adjacent forest fraction
    forest_mask = (init_grid == 4).astype(np.float32)
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            if dr == 0 and dc == 0:
                continue
            shifted = np.roll(np.roll(forest_mask, dr, axis=0), dc, axis=1)
            feats[:, :, 1] += shifted
    feats[:, :, 1] /= 8.0  # normalise to [0,1]

    # Feature 2: distance to nearest Settlement or Ruin
    settle_mask = np.isin(init_grid, [1, 3])
    if settle_mask.any():
        dist = distance_transform_edt(~settle_mask).astype(np.float32)
        feats[:, :, 2] = dist / (dist.max() + 1e-6)
    else:
        feats[:, :, 2] = 1.0  # no settlements

    return feats


# ─── Model ────────────────────────────────────────────────────────────────────

class ConvCNP_C(nn.Module):
    """
    Option C ConvCNP: identical to model.py but with 3 extra mechanic input channels.
    Drop-in replacement — forward() takes the same arguments plus optional
    `mechanic_features` (B, 3, 40, 40).
    """

    def __init__(self, num_classes=6):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(21, 64, 3, padding=1),   # 21 = 18 original + 3 mechanic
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
                context_mask=None, mechanic_features=None, temperature=1.0):
        """
        x_map:             (B, 6, 40, 40)  initial terrain one-hot
        context_patches:   (B, N, 11, 15, 15) viewport observations
        context_pos:       (B, N, 2)  viewport (x, y) positions
        context_mask:      (B, N)     1 = valid patch, 0 = padding
        mechanic_features: (B, 3, 40, 40) coastal_dist, adj_forest, settle_dist
                           If None, zeros are used (model degrades to Option A).
        """
        B = x_map.size(0)

        # Build viewport canvas — same logic as model.py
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

        # Mechanic features — zeros if not provided
        if mechanic_features is None:
            mechanic_features = torch.zeros(B, 3, 40, 40, device=x_map.device)

        # 6 + 11 + 1 + 3 = 21 channels
        in_tensor = torch.cat([x_map, viewport_canvas, viewport_mask,
                                mechanic_features], dim=1)

        logits = self.cnn(in_tensor)
        probs  = F.softmax(logits / temperature, dim=1)
        probs  = (probs * 0.94) + 0.01   # built-in 0.01 floor
        return probs
