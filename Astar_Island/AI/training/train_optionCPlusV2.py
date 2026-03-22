"""
OptionCPlusV2 Training Script
==============================
Trains ConvCNP_V2 — Option C with one additional mechanic feature:

  is_water_adjacent: binary flag, 1 if any of 8 initial-terrain neighbours
  is Ocean (terrain 10). Computed via morphological dilation so fjord-adjacent
  land cells receive the same signal as edge-coast cells.

All other training decisions are identical to train_optionC.py:
  - Entropy-weighted KL loss
  - Cross-seed aggregated viewport canvas (not used directly but stored)
  - Cosine annealing LR
  - Augmentation: random flips + diagonal transpose

Usage:
    python training/train_optionCPlusV2.py --data data/raw --epochs 100
"""

import os, sys, json, torch, torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.model_optionCPlusV2 import ConvCNP_V2, compute_mechanic_features_v2
from utils import one_hot_encode, encode_observation_with_settlements


# ─── Loss ─────────────────────────────────────────────────────────────────────

def entropy_weighted_kl(p, q):
    p = torch.clamp(p, 1e-8)
    q = torch.clamp(q, 1e-8)
    H  = -(p * torch.log(p)).sum(-1)
    KL = (p * torch.log(p / q)).sum(-1)
    return ((H * KL).sum((1, 2)) / (H.sum((1, 2)) + 1e-8)).mean()


# ─── Dataset ──────────────────────────────────────────────────────────────────

class OptionCPlusV2Dataset(Dataset):
    """
    Identical to OptionCDataset except mechanic_features has 4 channels
    (adds is_water_adjacent) and is shaped (4, 40, 40) instead of (3, 40, 40).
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

            for sd in seeds:
                si = sd["seed_index"]
                obs_list = sd.get("observations", [])

                # Initial map
                init_grid = np.array(sd["initial_info"]["grid"])
                init_t = torch.tensor(
                    one_hot_encode(init_grid), dtype=torch.float32
                ).permute(2, 0, 1)   # (6,40,40)

                # 4-channel mechanic features
                mech_np = compute_mechanic_features_v2(init_grid)
                mech_t  = torch.tensor(mech_np).permute(2, 0, 1)   # (4,40,40)

                # Per-patch viewports
                patches, pos, ctx_mask = [], [], []
                for i, obs in enumerate(obs_list):
                    if i >= max_patches:
                        break
                    v = obs["viewport"]
                    patch = torch.tensor(
                        encode_observation_with_settlements(
                            obs["result"]["grid"],
                            obs["result"].get("settlements", []),
                            v["w"], v["h"]
                        ), dtype=torch.float32
                    ).permute(2, 0, 1)
                    patches.append(patch)
                    pos.append([v["x"], v["y"]])
                    ctx_mask.append(1.0)
                while len(patches) < max_patches:
                    patches.append(torch.zeros(11, 15, 15))
                    pos.append([0, 0])
                    ctx_mask.append(0.0)
                patches_t  = torch.stack(patches)
                pos_t      = torch.tensor(pos,      dtype=torch.float32)
                mask_t     = torch.tensor(ctx_mask, dtype=torch.float32)

                # GT
                gt_raw = sd["ground_truth"]
                gt_arr = np.array(
                    gt_raw["ground_truth"] if isinstance(gt_raw, dict) else gt_raw
                )
                if gt_arr.ndim == 2:
                    gt_arr = one_hot_encode(gt_arr, num_classes=6)
                gt_t = torch.tensor(gt_arr, dtype=torch.float32).permute(2, 0, 1)

                self.samples.append(dict(
                    init=init_t, mech=mech_t,
                    patches=patches_t, pos=pos_t, ctx_mask=mask_t,
                    gt=gt_t,
                ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        init     = s["init"].clone()
        mech     = s["mech"].clone()
        patches  = s["patches"].clone()
        pos      = s["pos"].clone()
        ctx_mask = s["ctx_mask"].clone()
        gt       = s["gt"].clone()

        # Augmentation: random flips + diagonal transpose
        if torch.rand(1) > 0.5:
            init    = torch.flip(init,    [2])
            patches = torch.flip(patches, [3])
            gt      = torch.flip(gt,      [2])
            mech    = torch.flip(mech,    [2])
            pos[:, 0] = 40 - pos[:, 0] - 15
        if torch.rand(1) > 0.5:
            init    = torch.flip(init,    [1])
            patches = torch.flip(patches, [2])
            gt      = torch.flip(gt,      [1])
            mech    = torch.flip(mech,    [1])
            pos[:, 1] = 40 - pos[:, 1] - 15
        if torch.rand(1) > 0.5:
            init    = init.transpose(1, 2)
            patches = patches.transpose(2, 3)
            gt      = gt.transpose(1, 2)
            mech    = mech.transpose(1, 2)
            pos[:, 0], pos[:, 1] = pos[:, 1].clone(), pos[:, 0].clone()

        return init, mech, patches, pos, ctx_mask, gt


# ─── Training ─────────────────────────────────────────────────────────────────

def train_optionCPlusV2(data_dir="data/raw", epochs=100, batch_size=4,
                        lr=1e-3, save_path="weights/prod/convcnp_optionCPlusV2.pth",
                        warm_start=True, exclude_ids=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[OptionCPlusV2] Device: {device}")

    ds = OptionCPlusV2Dataset(data_dir, exclude_ids=exclude_ids)
    print(f"[OptionCPlusV2] Samples: {len(ds)}")
    if not ds:
        print("[OptionCPlusV2] No data.")
        return

    val_n    = max(1, int(len(ds) * 0.15))
    train_ds, val_ds = torch.utils.data.random_split(ds, [len(ds) - val_n, val_n])
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)

    model = ConvCNP_V2().to(device)
    print(f"[OptionCPlusV2] Params: {sum(p.numel() for p in model.parameters()):,}")

    if warm_start and os.path.exists(save_path):
        try:
            model.load_state_dict(torch.load(save_path, map_location=device))
            print(f"[OptionCPlusV2] Warm-start from {save_path}")
        except Exception as e:
            print(f"[OptionCPlusV2] Warm-start failed ({e}), starting fresh.")

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    opt   = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    best  = float("inf")

    for ep in range(epochs):
        model.train()
        tl = 0
        for batch in tqdm(train_dl, desc=f"Ep{ep+1}/{epochs}"):
            init, mech, patches, pos, ctx_mask, gt = [x.to(device) for x in batch]
            opt.zero_grad()
            pred = model(init, patches, pos,
                         context_mask=ctx_mask,
                         mechanic_features=mech).permute(0, 2, 3, 1)
            loss = entropy_weighted_kl(gt.permute(0, 2, 3, 1), pred)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item()
        sched.step()

        model.eval()
        vl = 0
        with torch.no_grad():
            for batch in val_dl:
                init, mech, patches, pos, ctx_mask, gt = [x.to(device) for x in batch]
                pred = model(init, patches, pos,
                             context_mask=ctx_mask,
                             mechanic_features=mech).permute(0, 2, 3, 1)
                vl += entropy_weighted_kl(gt.permute(0, 2, 3, 1), pred).item()

        va = vl / len(val_dl)
        print(f"  Ep{ep+1:3d} | train={tl/len(train_dl):.4f} | val={va:.4f} | lr={sched.get_last_lr()[0]:.6f}")
        if va < best:
            best = va
            torch.save(model.state_dict(), save_path)
            print(f"  -> Saved best ({best:.4f}) to {save_path}")

    print(f"[OptionCPlusV2] Done. Best val: {best:.4f}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data",   default="data/raw")
    p.add_argument("--epochs", type=int,   default=100)
    p.add_argument("--batch",  type=int,   default=4)
    p.add_argument("--lr",     type=float, default=1e-3)
    p.add_argument("--save",   default="weights/prod/convcnp_optionCPlusV2.pth")
    p.add_argument("--no-warm-start", action="store_true")
    args = p.parse_args()
    train_optionCPlusV2(args.data, args.epochs, args.batch, args.lr, args.save,
                        not args.no_warm_start)
