"""
Yolo Training Script
====================
Identical architecture to OptionC (ConvCNP_C) but with two targeted improvements:

1. Consistent temperature calibration:
   Trained at temperature=0.85 and evaluated at temperature=0.85.
   When training and inference temperatures mismatch, the model's logit scale is
   miscalibrated — sharpening at inference hurts.  Training at 0.85 makes the
   model learn distributions that are already slightly sharpened, so using the
   same temperature at inference is self-consistent.

NOTE — terrain-aware loss was tested (ruin×4, port×3) and found to cause
catastrophic failures on held-out rounds: ruins are 0% in GT across all rounds
(mask never fires), and port upweighting destabilises LOO folds for port-absent
rounds.  The loss function is therefore plain entropy-weighted KL, identical to
optionC — only the temperature differs.

Everything else is identical to train_optionC:
  - ConvCNP_C architecture
  - Plus-training dataset (cross-seed pairs + observation subset)
  - Cosine-annealing LR, AdamW, gradient clipping
  - Warm-start support, LOO exclude_ids support

Saves to weights/prod/convcnp_yolo.pth.

Usage:
    python training/train_yolo.py --data data/raw --epochs 100
"""

import os, sys, json, random, torch, torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.model_optionC import ConvCNP_C, compute_mechanic_features
from utils import one_hot_encode, encode_observation_with_settlements


# ─── Loss ─────────────────────────────────────────────────────────────────────

def entropy_weighted_kl(p, q):
    """Standard entropy-weighted KL — identical to optionC loss."""
    p = torch.clamp(p, 1e-8)
    q = torch.clamp(q, 1e-8)
    H  = -(p * torch.log(p)).sum(-1)
    KL = (p * torch.log(p / q)).sum(-1)
    return ((H * KL).sum((1, 2)) / (H.sum((1, 2)) + 1e-8)).mean()


# ─── Dataset (identical to OptionC plus-training) ─────────────────────────────

class YoloDataset(Dataset):
    """
    Same plus-training dataset as OptionC:
      - Cross-seed pairs (N² samples/round)
      - Observation subset sampling per epoch
      - Flip + diagonal augmentations
    """

    def __init__(self, data_dir, max_patches=10, exclude_ids=None):
        self.max_patches = max_patches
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

            seed_data = {}
            for sd in seeds:
                si = sd["seed_index"]
                init_grid = np.array(sd["initial_info"]["grid"])
                init_t = torch.tensor(
                    one_hot_encode(init_grid), dtype=torch.float32
                ).permute(2, 0, 1)

                mech_t = torch.tensor(
                    compute_mechanic_features(init_grid), dtype=torch.float32
                ).permute(2, 0, 1)

                gt_raw = sd["ground_truth"]
                gt_arr = np.array(gt_raw["ground_truth"] if isinstance(gt_raw, dict) else gt_raw)
                if gt_arr.ndim == 2:
                    gt_arr = one_hot_encode(gt_arr, num_classes=6)
                gt_t = torch.tensor(gt_arr, dtype=torch.float32).permute(2, 0, 1)

                obs_list = sd.get("observations", [])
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
                n_real = len(patches)
                while len(patches) < max_patches:
                    patches.append(torch.zeros(11, 15, 15))
                    pos.append([0, 0])
                    ctx_mask.append(0.0)

                seed_data[si] = dict(
                    init=init_t, mech=mech_t, gt=gt_t,
                    patches=torch.stack(patches),
                    pos=torch.tensor(pos, dtype=torch.float32),
                    ctx_mask=torch.tensor(ctx_mask, dtype=torch.float32),
                    n_real=n_real,
                )

            # Cross-seed pairs
            for target_si, target_d in seed_data.items():
                for context_si, context_d in seed_data.items():
                    self.samples.append(dict(
                        init=target_d["init"],
                        mech=target_d["mech"],
                        patches=context_d["patches"],
                        pos=context_d["pos"],
                        ctx_mask=context_d["ctx_mask"],
                        n_real=context_d["n_real"],
                        gt=target_d["gt"],
                    ))

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        init     = s["init"].clone()
        mech     = s["mech"].clone()
        patches  = s["patches"].clone()
        pos      = s["pos"].clone()
        ctx_mask = s["ctx_mask"].clone()
        gt       = s["gt"].clone()
        n_real   = s["n_real"]

        # Observation subset
        if n_real > 1:
            k = random.randint(1, n_real)
            keep = sorted(random.sample(range(n_real), k))
            subset_mask = torch.zeros(self.max_patches)
            for i in keep:
                subset_mask[i] = 1.0
            ctx_mask = ctx_mask * subset_mask

        # Augmentations
        if torch.rand(1) > 0.5:
            init = torch.flip(init, [2]); patches = torch.flip(patches, [3])
            gt   = torch.flip(gt,   [2]); mech    = torch.flip(mech,    [2])
            pos[:, 0] = 40 - pos[:, 0] - 15
        if torch.rand(1) > 0.5:
            init = torch.flip(init, [1]); patches = torch.flip(patches, [2])
            gt   = torch.flip(gt,   [1]); mech    = torch.flip(mech,    [1])
            pos[:, 1] = 40 - pos[:, 1] - 15
        if torch.rand(1) > 0.5:
            init = init.transpose(1, 2); patches = patches.transpose(2, 3)
            gt   = gt.transpose(1, 2);   mech    = mech.transpose(1, 2)
            pos[:, 0], pos[:, 1] = pos[:, 1].clone(), pos[:, 0].clone()

        return init, mech, patches, pos, ctx_mask, gt


# ─── Training ─────────────────────────────────────────────────────────────────

TRAIN_TEMPERATURE = 0.85   # must match yolo inference temperature


def train_yolo(data_dir="data/raw", epochs=100, batch_size=4,
               lr=1e-3, save_path="weights/prod/convcnp_yolo.pth",
               warm_start=True, exclude_ids=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Yolo] Device: {device}")

    ds = YoloDataset(data_dir, exclude_ids=exclude_ids)
    print(f"[Yolo] Samples: {len(ds)} (cross-seed pairs + subset aug)")
    if not ds:
        print("[Yolo] No data.")
        return

    val_n = max(1, int(len(ds) * 0.15))
    train_ds, val_ds = torch.utils.data.random_split(ds, [len(ds) - val_n, val_n])
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)

    model = ConvCNP_C().to(device)
    print(f"[Yolo] Params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"[Yolo] Training temperature: {TRAIN_TEMPERATURE}")

    if warm_start and os.path.exists(save_path):
        try:
            model.load_state_dict(torch.load(save_path, map_location=device))
            print(f"[Yolo] Warm-start from {save_path}")
        except Exception as e:
            print(f"[Yolo] Warm-start failed ({e}), starting fresh.")

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    opt   = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    best  = float("inf")

    for ep in range(epochs):
        model.train(); tl = 0
        for batch in tqdm(train_dl, desc=f"Ep{ep+1}/{epochs}"):
            init, mech, patches, pos, ctx_mask, gt = [x.to(device) for x in batch]
            opt.zero_grad()
            pred = model(init, patches, pos,
                         context_mask=ctx_mask,
                         mechanic_features=mech,
                         temperature=TRAIN_TEMPERATURE).permute(0, 2, 3, 1)
            loss = entropy_weighted_kl(gt.permute(0, 2, 3, 1), pred)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item()
        sched.step()

        model.eval(); vl = 0
        with torch.no_grad():
            for batch in val_dl:
                init, mech, patches, pos, ctx_mask, gt = [x.to(device) for x in batch]
                pred = model(init, patches, pos,
                             context_mask=ctx_mask,
                             mechanic_features=mech,
                             temperature=TRAIN_TEMPERATURE).permute(0, 2, 3, 1)
                vl += entropy_weighted_kl(gt.permute(0, 2, 3, 1), pred).item()

        va = vl / len(val_dl)
        print(f"  Ep{ep+1:3d} | train={tl/len(train_dl):.4f} | val={va:.4f} | lr={sched.get_last_lr()[0]:.6f}")
        if va < best:
            best = va
            torch.save(model.state_dict(), save_path)
            print(f"  -> Saved best ({best:.4f}) to {save_path}")

    print(f"[Yolo] Done. Best val: {best:.4f}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data",       default="data/raw")
    p.add_argument("--epochs",     type=int,   default=100)
    p.add_argument("--batch",      type=int,   default=4)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--save",       default="weights/prod/convcnp_yolo.pth")
    p.add_argument("--no-warm-start", action="store_true")
    args = p.parse_args()
    train_yolo(args.data, args.epochs, args.batch, args.lr, args.save,
               not args.no_warm_start)
