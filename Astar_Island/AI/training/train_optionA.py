"""
Option A: Original proven ConvCNP (model.py) retrained on all rounds.

Improvements over the original train.py:
1. Pure entropy-weighted KL loss — matches exact tournament metric
2. Cross-seed viewport sharing — other seeds' viewports shown as training context
   so model learns that the same map cell can show different classes stochastically
3. Cosine annealing LR schedule
4. Saves to convcnp_optionA.pth — does not touch the working convcnp.pth

Usage:
    python train_optionA.py --data data/raw --epochs 30
"""

import os, sys, json, torch, torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tqdm import tqdm

# Allow imports from parent directory (models/, utils.py)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.model import ConvCNP
from utils import one_hot_encode, encode_observation_with_settlements


def entropy_weighted_kl(p, q):
    """Exact tournament scoring loss. p=GT, q=pred, both (B,40,40,6)."""
    p = torch.clamp(p, 1e-8)
    q = torch.clamp(q, 1e-8)
    H  = -(p * torch.log(p)).sum(-1)
    KL = (p * torch.log(p / q)).sum(-1)
    return ((H * KL).sum((1,2)) / (H.sum((1,2)) + 1e-8)).mean()


def encode_obs_list(obs_list, max_patches=10):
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


class OptionADataset(Dataset):
    """
    For each seed produces TWO training samples:
      1. Own viewports as context  → predict own GT
      2. Other seeds' viewports as context → predict own GT
         (teaches model that viewports are stochastic samples of the same map)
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
            seed_obs = {s["seed_index"]: s.get("observations", []) for s in seeds}

            for sd in seeds:
                si = sd["seed_index"]
                init_t = torch.tensor(
                    one_hot_encode(sd["initial_info"]["grid"]), dtype=torch.float32
                ).permute(2, 0, 1)

                gt_raw = sd["ground_truth"]
                gt_arr = np.array(gt_raw["ground_truth"] if isinstance(gt_raw, dict) else gt_raw)
                if gt_arr.ndim == 2:
                    gt_arr = one_hot_encode(gt_arr, num_classes=6)
                gt_t = torch.tensor(gt_arr, dtype=torch.float32).permute(2, 0, 1)

                # Sample 1: own viewports
                p, pos, m = encode_obs_list(seed_obs[si], max_patches)
                self.samples.append(dict(init=init_t, patches=p, pos=pos, mask=m, gt=gt_t))

                # Sample 2: other seeds' viewports (cross-seed)
                other_obs = []
                for oi, ol in seed_obs.items():
                    if oi != si:
                        other_obs.extend(ol)
                if other_obs:
                    p2, pos2, m2 = encode_obs_list(other_obs, max_patches)
                    self.samples.append(dict(init=init_t, patches=p2, pos=pos2, mask=m2, gt=gt_t))

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        init, patches, pos, mask, gt = (
            s["init"].clone(), s["patches"].clone(),
            s["pos"].clone(),  s["mask"].clone(), s["gt"].clone()
        )
        # Augmentation: flips + diagonal
        if torch.rand(1) > 0.5:
            init = torch.flip(init, [2]); patches = torch.flip(patches, [3])
            gt   = torch.flip(gt,   [2]); pos[:, 0] = 40 - pos[:, 0] - 15
        if torch.rand(1) > 0.5:
            init = torch.flip(init, [1]); patches = torch.flip(patches, [2])
            gt   = torch.flip(gt,   [1]); pos[:, 1] = 40 - pos[:, 1] - 15
        if torch.rand(1) > 0.5:
            init = init.transpose(1, 2); patches = patches.transpose(2, 3)
            gt   = gt.transpose(1, 2)
            pos[:, 0], pos[:, 1] = pos[:, 1].clone(), pos[:, 0].clone()
        return init, patches, pos, mask, gt


def train_optionA(data_dir="data/raw", epochs=30, batch_size=4,
                  lr=1e-3, save_path="weights/prod/convcnp_optionA.pth",
                  warm_start=True, exclude_ids=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[OptionA] Device: {device}")

    ds = OptionADataset(data_dir, exclude_ids=exclude_ids)
    print(f"[OptionA] Samples: {len(ds)} (own + cross-seed)")
    if not ds:
        print("[OptionA] No data."); return

    val_n = max(1, int(len(ds) * 0.15))
    train_ds, val_ds = torch.utils.data.random_split(ds, [len(ds) - val_n, val_n])
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)

    model = ConvCNP().to(device)
    print(f"[OptionA] Params: {sum(p.numel() for p in model.parameters()):,}")

    if warm_start and os.path.exists(save_path):
        try:
            model.load_state_dict(torch.load(save_path, map_location=device))
            print(f"[OptionA] Warm-start from {save_path}")
        except Exception as e:
            print(f"[OptionA] Warm-start failed ({e}), starting fresh.")

    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    best = float("inf")

    for ep in range(epochs):
        model.train()
        tl = 0
        for init, patches, pos, mask, gt in tqdm(train_dl, desc=f"Ep{ep+1}/{epochs}"):
            init, patches, pos, mask, gt = (x.to(device) for x in [init, patches, pos, mask, gt])
            opt.zero_grad()
            pred = model(init, patches, pos, context_mask=mask).permute(0,2,3,1)
            loss = entropy_weighted_kl(gt.permute(0,2,3,1), pred)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item()
        sched.step()

        model.eval(); vl = 0
        with torch.no_grad():
            for init, patches, pos, mask, gt in val_dl:
                init, patches, pos, mask, gt = (x.to(device) for x in [init, patches, pos, mask, gt])
                pred = model(init, patches, pos, context_mask=mask).permute(0,2,3,1)
                vl += entropy_weighted_kl(gt.permute(0,2,3,1), pred).item()

        va = vl / len(val_dl)
        print(f"  Ep{ep+1:3d} | train={tl/len(train_dl):.4f} | val={va:.4f} | lr={sched.get_last_lr()[0]:.6f}")
        if va < best:
            best = va
            torch.save(model.state_dict(), save_path)
            print(f"  -> Saved best ({best:.4f}) to {save_path}")

    print(f"[OptionA] Done. Best val: {best:.4f}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data",   default="data/raw")
    p.add_argument("--epochs", type=int,   default=30)
    p.add_argument("--batch",  type=int,   default=4)
    p.add_argument("--lr",     type=float, default=1e-3)
    p.add_argument("--save",   default="weights/convcnp_optionA.pth")
    p.add_argument("--no-warm-start", action="store_true")
    args = p.parse_args()
    train_optionA(args.data, args.epochs, args.batch, args.lr, args.save,
                  not args.no_warm_start)
