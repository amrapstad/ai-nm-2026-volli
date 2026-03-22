"""
OptionCPlus Training Script
============================
Trains ConvCNP_Plus with four improvements over Option C:

1. Mountain-masked loss: mountain cells are excluded from the entropy-weighted KL.
   Mountains are 100% deterministic (never change) — including them in the loss
   wastes gradient signal that should go to stochastic cells.

2. Settlement density feature (Gaussian sigma=3) replaces nearest-distance.
   Captures expansion pressure from the entire local settlement neighbourhood.

3. Mechanic features built from partially-revealed year-50 map.
   Viewport observations are used to update the composite map before computing
   mechanic features, making forest/settlement features contextually accurate.

4. Cross-seed aggregated canvas actually passed to the model (fixes Option C bug
   where the aggregated canvas was computed but never used in the forward pass).
"""

import os, sys, json, torch, torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tqdm import tqdm

# Allow imports from parent directory (models/, utils.py)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.model_optionCPlus import ConvCNP_Plus, compute_mechanic_features_plus, build_observed_map
from utils import one_hot_encode, encode_observation_with_settlements


# ─── Mountain-masked entropy-weighted KL ──────────────────────────────────────

def entropy_weighted_kl_masked(p, q, mountain_mask):
    """
    Entropy-weighted KL divergence with mountain cells excluded.

    p, q:          (B, 40, 40, 6)  GT and predicted distributions
    mountain_mask: (B, 40, 40)     float, 1=non-mountain, 0=mountain
    """
    p = torch.clamp(p, 1e-8)
    q = torch.clamp(q, 1e-8)
    H  = -(p * torch.log(p)).sum(-1)           # (B, 40, 40) GT entropy
    KL = (p * torch.log(p / q)).sum(-1)         # (B, 40, 40) per-cell KL
    H_masked  = H  * mountain_mask
    wKL       = H  * KL * mountain_mask
    return (wKL.sum((1, 2)) / (H_masked.sum((1, 2)) + 1e-8)).mean()


# ─── Cross-seed aggregated canvas ─────────────────────────────────────────────

def build_aggregated_canvas(all_obs_lists):
    """
    Average all seeds' viewport results into a soft probability canvas.

    all_obs_lists: list of 5 observation lists (one per seed).
    Returns:
        canvas (11, 40, 40) float32  — probability-weighted average across seeds
        mask   ( 1, 40, 40) float32  — fraction of seeds that observed each cell
    """
    count  = np.zeros((40, 40), dtype=np.float32)
    canvas = np.zeros((11, 40, 40), dtype=np.float32)

    for obs_list in all_obs_lists:
        for obs in obs_list:
            v = obs["viewport"]
            x, y, w, h = v["x"], v["y"], v["w"], v["h"]
            patch = encode_observation_with_settlements(
                obs["result"]["grid"], obs["result"].get("settlements", []), w, h
            )
            patch_t = np.array(patch, dtype=np.float32).transpose(2, 0, 1)
            r1, r2 = y, min(y + h, 40)
            c1, c2 = x, min(x + w, 40)
            canvas[:, r1:r2, c1:c2] += patch_t[:, :r2-r1, :c2-c1]
            count[r1:r2, c1:c2]     += 1.0

    observed = count > 0
    canvas[:, observed] /= count[observed]
    n_seeds = max(len(all_obs_lists), 1)
    mask = (count / n_seeds).clip(0, 1)[np.newaxis]   # (1,40,40)
    return canvas.astype(np.float32), mask.astype(np.float32)


def encode_obs_list_standard(obs_list, max_patches=10):
    """Standard per-patch encoding for the fallback context_patches tensor."""
    patches, pos, mask = [], [], []
    for i, obs in enumerate(obs_list):
        if i >= max_patches:
            break
        v = obs["viewport"]
        patch = torch.tensor(
            encode_observation_with_settlements(
                obs["result"]["grid"], obs["result"].get("settlements", []),
                v["w"], v["h"]
            ), dtype=torch.float32
        ).permute(2, 0, 1)
        patches.append(patch)
        pos.append([v["x"], v["y"]])
        mask.append(1.0)
    while len(patches) < max_patches:
        patches.append(torch.zeros(11, 15, 15))
        pos.append([0, 0])
        mask.append(0.0)
    return (torch.stack(patches),
            torch.tensor(pos, dtype=torch.float32),
            torch.tensor(mask, dtype=torch.float32))


# ─── Dataset ──────────────────────────────────────────────────────────────────

class OptionCPlusDataset(Dataset):
    """
    For each seed with GT produces one sample containing:
    - init:        (6,40,40)  initial terrain one-hot
    - mech:        (3,40,40)  mechanic features from composite (init + observed year-50)
    - patches:     (10,11,15,15)  individual seed viewports (fallback)
    - pos:         (10,2)
    - ctx_mask:    (10,)
    - agg_canvas:  (11,40,40) cross-seed aggregated viewport canvas
    - agg_mask:    (1,40,40)  fraction of seeds that observed each cell
    - mountain_mask:(40,40)   float, 1=non-mountain for loss masking
    - gt:          (6,40,40)  ground truth distribution
    """

    def __init__(self, data_dir, max_patches=10, exclude_ids=None):
        self.samples = []
        exclude = set(exclude_ids) if exclude_ids else set()

        for f in sorted(Path(data_dir).glob("*.json")):
            with open(f) as fp:
                data = json.load(fp)
            if data.get("round_id") in exclude:
                continue

            seeds = [s for s in data.get("seeds", []) if s.get("ground_truth")]
            if not seeds:
                continue

            seed_obs = {s["seed_index"]: s.get("observations", []) for s in seeds}
            all_obs  = list(seed_obs.values())

            # Cross-seed aggregated canvas (shared across all seeds in this round)
            agg_canvas, agg_mask = build_aggregated_canvas(all_obs)
            agg_canvas_t = torch.tensor(agg_canvas)   # (11,40,40)
            agg_mask_t   = torch.tensor(agg_mask)     # ( 1,40,40)

            for sd in seeds:
                si       = sd["seed_index"]
                obs_list = seed_obs[si]

                # Initial map
                init_grid = np.array(sd["initial_info"]["grid"])
                init_t    = torch.tensor(
                    one_hot_encode(init_grid), dtype=torch.float32
                ).permute(2, 0, 1)   # (6,40,40)

                # Mountain mask for loss — 1 everywhere except initial mountains
                mtn_mask = torch.tensor(
                    (init_grid != 5).astype(np.float32)
                )   # (40,40)

                # Mechanic features from composite map (init + viewport observations)
                observed_map = build_observed_map(init_grid, obs_list)
                mech_np = compute_mechanic_features_plus(init_grid, observed_map)
                mech_t  = torch.tensor(mech_np).permute(2, 0, 1)   # (3,40,40)

                # Per-patch viewports (fallback path)
                patches, pos, ctx_mask = encode_obs_list_standard(obs_list, max_patches)

                # GT
                gt_raw = sd["ground_truth"]
                gt_arr = np.array(
                    gt_raw["ground_truth"] if isinstance(gt_raw, dict) else gt_raw
                )
                if gt_arr.ndim == 2:
                    gt_arr = one_hot_encode(gt_arr, num_classes=6)
                gt_t = torch.tensor(gt_arr, dtype=torch.float32).permute(2, 0, 1)

                self.samples.append(dict(
                    init=init_t,
                    mech=mech_t,
                    patches=patches,
                    pos=pos,
                    ctx_mask=ctx_mask,
                    agg_canvas=agg_canvas_t,
                    agg_mask=agg_mask_t,
                    mountain_mask=mtn_mask,
                    gt=gt_t,
                ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        init      = s["init"].clone()
        mech      = s["mech"].clone()
        patches   = s["patches"].clone()
        pos       = s["pos"].clone()
        ctx_mask  = s["ctx_mask"].clone()
        agg_c     = s["agg_canvas"].clone()
        agg_m     = s["agg_mask"].clone()
        mtn_mask  = s["mountain_mask"].clone()
        gt        = s["gt"].clone()

        # Augmentation: random flips + diagonal transpose
        if torch.rand(1) > 0.5:
            init    = torch.flip(init,    [2])
            patches = torch.flip(patches, [3])
            gt      = torch.flip(gt,      [2])
            mech    = torch.flip(mech,    [2])
            agg_c   = torch.flip(agg_c,   [2])
            agg_m   = torch.flip(agg_m,   [2])
            mtn_mask= torch.flip(mtn_mask,[1])
            pos[:, 0] = 40 - pos[:, 0] - 15
        if torch.rand(1) > 0.5:
            init    = torch.flip(init,    [1])
            patches = torch.flip(patches, [2])
            gt      = torch.flip(gt,      [1])
            mech    = torch.flip(mech,    [1])
            agg_c   = torch.flip(agg_c,   [1])
            agg_m   = torch.flip(agg_m,   [1])
            mtn_mask= torch.flip(mtn_mask,[0])
            pos[:, 1] = 40 - pos[:, 1] - 15
        if torch.rand(1) > 0.5:
            init    = init.transpose(1, 2)
            patches = patches.transpose(2, 3)
            gt      = gt.transpose(1, 2)
            mech    = mech.transpose(1, 2)
            agg_c   = agg_c.transpose(1, 2)
            agg_m   = agg_m.transpose(1, 2)
            mtn_mask= mtn_mask.transpose(0, 1)
            pos[:, 0], pos[:, 1] = pos[:, 1].clone(), pos[:, 0].clone()

        return init, mech, patches, pos, ctx_mask, agg_c, agg_m, mtn_mask, gt


# ─── Training ──────────────────────────────────────────────────────────────────

def train_optionCPlus(data_dir="data/raw", epochs=50, batch_size=4,
                      lr=1e-3, save_path="weights/prod/convcnp_optionCPlus.pth",
                      warm_start=True, exclude_ids=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[OptionCPlus] Device: {device}")

    ds = OptionCPlusDataset(data_dir, exclude_ids=exclude_ids)
    print(f"[OptionCPlus] Samples: {len(ds)}")
    if not ds:
        print("[OptionCPlus] No data.")
        return

    val_n    = max(1, int(len(ds) * 0.15))
    train_ds, val_ds = torch.utils.data.random_split(ds, [len(ds) - val_n, val_n])
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)

    model = ConvCNP_Plus().to(device)
    print(f"[OptionCPlus] Params: {sum(p.numel() for p in model.parameters()):,}")

    if warm_start and os.path.exists(save_path):
        try:
            model.load_state_dict(torch.load(save_path, map_location=device))
            print(f"[OptionCPlus] Warm-start from {save_path}")
        except Exception as e:
            print(f"[OptionCPlus] Warm-start failed ({e}), starting fresh.")

    opt   = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    best  = float("inf")

    for ep in range(epochs):
        model.train()
        tl = 0
        for batch in tqdm(train_dl, desc=f"Ep{ep+1}/{epochs}"):
            init, mech, patches, pos, ctx_mask, agg_c, agg_m, mtn_mask, gt = \
                [x.to(device) for x in batch]

            opt.zero_grad()
            # Use cross-seed aggregated canvas as the prebuilt input
            pred = model(
                init,
                prebuilt_canvas=agg_c,
                prebuilt_mask=agg_m,
                mechanic_features=mech,
            ).permute(0, 2, 3, 1)   # (B,40,40,6)

            loss = entropy_weighted_kl_masked(
                gt.permute(0, 2, 3, 1), pred, mtn_mask
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item()
        sched.step()

        model.eval()
        vl = 0
        with torch.no_grad():
            for batch in val_dl:
                init, mech, patches, pos, ctx_mask, agg_c, agg_m, mtn_mask, gt = \
                    [x.to(device) for x in batch]
                pred = model(
                    init,
                    prebuilt_canvas=agg_c,
                    prebuilt_mask=agg_m,
                    mechanic_features=mech,
                ).permute(0, 2, 3, 1)
                vl += entropy_weighted_kl_masked(
                    gt.permute(0, 2, 3, 1), pred, mtn_mask
                ).item()

        va = vl / len(val_dl)
        print(f"  Ep{ep+1:3d} | train={tl/len(train_dl):.4f} | val={va:.4f} | lr={sched.get_last_lr()[0]:.6f}")
        if va < best:
            best = va
            torch.save(model.state_dict(), save_path)
            print(f"  -> Saved best ({best:.4f}) to {save_path}")

    print(f"[OptionCPlus] Done. Best val: {best:.4f}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data",   default="data/raw")
    p.add_argument("--epochs", type=int,   default=50)
    p.add_argument("--batch",  type=int,   default=4)
    p.add_argument("--lr",     type=float, default=1e-3)
    p.add_argument("--save",   default="weights/convcnp_optionCPlus.pth")
    p.add_argument("--no-warm-start", action="store_true")
    args = p.parse_args()
    train_optionCPlus(args.data, args.epochs, args.batch, args.lr, args.save,
                      not args.no_warm_start)
