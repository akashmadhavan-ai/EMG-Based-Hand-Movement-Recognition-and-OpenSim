#!/usr/bin/env python3
"""
Self-Supervised Masked Autoencoding (MAE) Pretraining for TinyMyoNet Encoder.

Trains strictly on unlabeled filtered sEMG windows from data/processed/filtered_npy/
and saves encoder-only weights compatible with:
  python src/04_tinymyo/eval_trial_level_loso.py --mode linear_probe --pretrained-ckpt <ckpt>
  python src/04_tinymyo/eval_trial_level_loso.py --mode full_ft --pretrained-ckpt <ckpt>
"""

import argparse
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

NPY_DIR = Path("data/processed/filtered_npy")
DEFAULT_OUT_CKPT = Path("results/myoaudit_phase2_tinymyo/pretrained_encoder.pt")
DEFAULT_SUBJECTS = [1, 2, 3, 4, 5]

WINDOW_SIZE = 400
PATCH_SIZE = 20          # Matches TinyMyoNet Conv1d(kernel_size=20, stride=20)
NUM_PATCHES = WINDOW_SIZE // PATCH_SIZE  # 20 patches per 400-sample window
IN_CHANNELS = 12


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    if not path.exists():
        return "MISSING"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_unlabeled_windows(subjects, window_size=WINDOW_SIZE, step_size=200):
    """Slice unlabeled windows across full filtered signals with per-subject Z-scoring."""
    X_list = []
    for s in subjects:
        npy_path = NPY_DIR / f"S{s}_E1_filtered.npy"
        if not npy_path.exists():
            raise FileNotFoundError(f"Missing signal file: {npy_path}")

        sig = np.load(npy_path).astype(np.float32)
        if sig.shape[0] == IN_CHANNELS and sig.shape[1] != IN_CHANNELS:
            sig = sig.T  # ensure (T, C)

        # Per-subject Z-score normalization (matches eval_trial_level_loso.py)
        mean = sig.mean(axis=0, keepdims=True)
        std = sig.std(axis=0, keepdims=True) + 1e-8
        sig = (sig - mean) / std

        for start in range(0, sig.shape[0] - window_size + 1, step_size):
            win = sig[start:start + window_size].T  # (C, W)
            X_list.append(win)

    X = np.stack(X_list, axis=0)
    return X


class TinyMyoMAE(nn.Module):
    """Exact TinyMyoNet encoder + lightweight patch-reconstruction head."""

    def __init__(self, in_channels=IN_CHANNELS, d_model=64, nhead=4,
                 num_layers=2, dropout=0.2, patch_size=PATCH_SIZE):
        super().__init__()
        self.patch_size = patch_size
        self.in_channels = in_channels

        # Encoder layers match TinyMyoNet attribute names exactly
        self.patch_embed = nn.Sequential(
            nn.Conv1d(in_channels, d_model, kernel_size=patch_size, stride=patch_size),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Learnable mask token + lightweight linear reconstruction decoder (dropped when saving)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.mask_token, std=0.02)
        self.decoder = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, in_channels * patch_size),
        )

    def patchify(self, x):
        # x: (B, C, W) -> (B, N_patches, C * patch_size)
        B, C, W = x.shape
        n = W // self.patch_size
        x = x.reshape(B, C, n, self.patch_size)
        return x.permute(0, 2, 1, 3).reshape(B, n, C * self.patch_size)

    def forward(self, x, mask_ratio=0.4):
        # 1. Tokenize patches
        tokens = self.patch_embed(x).transpose(1, 2)  # (B, N, D)
        B, N, D = tokens.shape

        # 2. Random patch mask (True = masked)
        mask = torch.rand(B, N, device=x.device) < mask_ratio
        mask_expanded = mask.unsqueeze(-1).float()
        tokens_masked = tokens * (1.0 - mask_expanded) + self.mask_token * mask_expanded

        # 3. Encode & reconstruct
        z = self.transformer(tokens_masked)
        pred_patches = self.decoder(z)  # (B, N, C * patch_size)
        target_patches = self.patchify(x)

        # 4. MSE loss computed ONLY on masked patches
        if mask.any():
            loss = ((pred_patches - target_patches) ** 2)[mask].mean()
        else:
            loss = ((pred_patches - target_patches) ** 2).mean()
        return loss


def parse_args():
    parser = argparse.ArgumentParser(description="Self-supervised MAE pretraining for TinyMyoNet")
    parser.add_argument("--subjects", type=int, nargs="+", default=DEFAULT_SUBJECTS,
                        help="Subjects used for unlabeled pretraining (default: 1 2 3 4 5).")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mask-ratio", type=float, default=0.4)
    parser.add_argument("--step-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-ckpt", type=Path, default=DEFAULT_OUT_CKPT)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"MAE Pretraining | device={device} | subjects={args.subjects} | mask_ratio={args.mask_ratio}")

    X = load_unlabeled_windows(args.subjects, window_size=WINDOW_SIZE, step_size=args.step_size)
    print(f"Loaded unlabeled windows: X={X.shape}")

    loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=args.batch_size, shuffle=True)
    model = TinyMyoMAE(in_channels=X.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    t0 = time.time()
    loss_history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for (xb,) in loader:
            xb = xb.to(device)
            optimizer.zero_grad()
            loss = model(xb, mask_ratio=args.mask_ratio)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(xb)
        scheduler.step()
        avg_loss = total_loss / len(X)
        loss_history.append(round(avg_loss, 6))
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"  Epoch {epoch:02d}/{args.epochs} | masked_MSE={avg_loss:.6f}")

    # Save encoder-only state dict matching TinyMyoNet exactly
    encoder_state = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if k.startswith("patch_embed.") or k.startswith("transformer.")
    }
    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(encoder_state, args.out_ckpt)

    meta_path = args.out_ckpt.with_suffix(".json")
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "subjects": args.subjects,
        "unlabeled_windows": int(X.shape[0]),
        "epochs": args.epochs,
        "mask_ratio": args.mask_ratio,
        "final_masked_mse": loss_history[-1],
        "loss_history": loss_history,
        "elapsed_seconds": round(time.time() - t0, 1),
        "checkpoint_sha256": sha256_file(args.out_ckpt),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\n[OK] Saved encoder checkpoint : {args.out_ckpt}")
    print(f"[OK] Saved pretraining meta   : {meta_path}")


if __name__ == "__main__":
    main()