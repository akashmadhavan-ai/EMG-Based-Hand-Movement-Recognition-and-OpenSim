import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.signal as signal
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# 1. TinyMyo-style Lightweight EMG Patch Transformer
# ---------------------------------------------------------------------------
class EMGTransformer(nn.Module):
    """
    Channel-independent patch Transformer for windowed sEMG.
    Input:  x of shape (B, C, T)  e.g. (B, 12, 400) for 200 ms @ 2000 Hz
    Output: logits of shape (B, num_classes)  (18 = Rest + 17 E1 gestures)
    """
    def __init__(
        self,
        n_chans: int = 12,
        n_times: int = 400,
        patch_size: int = 40,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        num_classes: int = 18,
    ):
        super().__init__()
        assert n_times % patch_size == 0, "n_times must be divisible by patch_size"
        self.n_chans = n_chans
        self.n_patches = n_times // patch_size
        self.patch_size = patch_size

        self.patch_embed = nn.Linear(patch_size, embed_dim)
        self.channel_embed = nn.Parameter(torch.zeros(1, n_chans, 1, embed_dim))
        self.time_embed = nn.Parameter(torch.zeros(1, 1, self.n_patches, embed_dim))
        nn.init.trunc_normal_(self.channel_embed, std=0.02)
        nn.init.trunc_normal_(self.time_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=depth, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim * n_chans, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        x = x.view(B, C, self.n_patches, self.patch_size)
        x = self.patch_embed(x) + self.channel_embed[:, :C] + self.time_embed
        x = x.view(B, C * self.n_patches, -1)
        x = self.encoder(x)
        x = self.norm(x)
        x = x.view(B, C, self.n_patches, -1).mean(dim=2)
        x = x.flatten(start_dim=1)
        return self.head(x)


# ---------------------------------------------------------------------------
# 2. Preprocessing for Raw NinaPro DB2 .mat Files (20-450 Hz Butterworth)
# ---------------------------------------------------------------------------
def channel_zscore(x: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=(0, 2), keepdims=True)
    std = x.std(axis=(0, 2), keepdims=True) + 1e-6
    return ((x - mean) / std).astype(np.float32)


def load_subject_mat(
    path: Path,
    fs: int = 2000,
    win_len: int = 400,
    step: int = 100,
    include_rest: bool = False,
) -> dict:
    """
    Load S*_E1_A1.mat, apply 4th-order 20-450 Hz zero-phase Butterworth bandpass,
    window into (N, C, win_len), and store rep + trial_id per (gesture, repetition).
    """
    mat = sio.loadmat(path)
    emg = mat["emg"].astype(np.float32)
    stim = mat["restimulus"].ravel().astype(np.int64)
    rep = mat["rerepetition"].ravel().astype(np.int64)

    sos = signal.butter(4, [20.0, 450.0], btype="bandpass", fs=fs, output="sos")
    emg = signal.sosfiltfilt(sos, emg, axis=0).astype(np.float32)

    X_list, y_list, rep_list, tid_list = [], [], [], []
    n_samples = emg.shape[0]
    for start in range(0, n_samples - win_len + 1, step):
        end = start + win_len
        label = int(stim[end - 1])
        r = int(rep[end - 1])
        if not include_rest and (label == 0 or r == 0):
            continue
        X_list.append(emg[start:end].T)
        y_list.append(label)
        rep_list.append(r)
        tid_list.append(label * 10 + r)

    X = np.stack(X_list, axis=0).astype(np.float32)
    return {
        "X": channel_zscore(X),
        "y": np.array(y_list, dtype=np.int64),
        "rep": np.array(rep_list, dtype=np.int64),
        "trial_id": np.array(tid_list, dtype=np.int64),
    }


def compute_metrics(logits: np.ndarray, y: np.ndarray, trial_id: np.ndarray) -> tuple[float, float]:
    preds = np.argmax(logits, axis=1)
    win_f1 = f1_score(y, preds, average="macro", zero_division=0)

    trial_true, trial_pred = [], []
    for tid in np.unique(trial_id):
        mask = trial_id == tid
        trial_true.append(int(np.bincount(y[mask]).argmax()))
        trial_pred.append(int(np.bincount(preds[mask]).argmax()))
    trial_f1 = f1_score(trial_true, trial_pred, average="macro", zero_division=0)
    return float(win_f1), float(trial_f1)


@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    out = []
    for (xb,) in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out, axis=0)


def set_encoder_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze everything except the final classification head."""
    raw = model.module if isinstance(model, nn.DataParallel) else model
    for name, param in raw.named_parameters():
        if name.startswith("head."):
            param.requires_grad = True
        else:
            param.requires_grad = trainable


# ---------------------------------------------------------------------------
# 3. Training & k=0..3 Calibration Fine-Tuning Loop (LOSO)
# ---------------------------------------------------------------------------
def train_and_calibrate_fold(
    fold_idx: int,
    test_subj: str,
    cache: dict,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray]:
    t0 = time.time()
    train_subjs = [s for s in cache if s != test_subj]

    X_train = np.concatenate([cache[s]["X"] for s in train_subjs], axis=0)
    y_train = np.concatenate([cache[s]["y"] for s in train_subjs], axis=0)

    d_test = cache[test_subj]
    X_test_all = d_test["X"]
    y_test_all = d_test["y"]
    rep_test_all = d_test["rep"]
    tid_test_all = d_test["trial_id"]

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )

    _, n_chans, n_times = X_train.shape
    model = EMGTransformer(
        n_chans=n_chans,
        n_times=n_times,
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        num_classes=args.num_classes,
    )
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    # Source-domain pre-training (39 subjects)
    for _ in range(args.epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

    rows = []

    # k = 0 (zero-shot LOSO)
    logits_k0 = predict_logits(model, X_test_all, args.batch_size, device)
    win_f1, trial_f1 = compute_metrics(logits_k0, y_test_all, tid_test_all)
    print(f"[{test_subj}] k=0 | win_F1={win_f1:.4f} | trial_F1={trial_f1:.4f}")
    rows.append({
        "fold": fold_idx,
        "subject": test_subj,
        "k_reps": 0,
        "window_macro_f1": win_f1,
        "trial_macro_f1": trial_f1,
    })

    # Snapshot base weights before any target adaptation
    base_state = copy.deepcopy(model.state_dict())
    export_logits, export_y, export_tid = logits_k0, y_test_all, tid_test_all

    # k = 1, 2, 3 target-subject calibration fine-tuning
    for k in (1, 2, 3):
        cal_mask = rep_test_all <= k
        eval_mask = rep_test_all > k
        if not np.any(cal_mask) or not np.any(eval_mask):
            continue

        model.load_state_dict(copy.deepcopy(base_state))
        set_encoder_trainable(model, trainable=not args.freeze_encoder_cal)
        trainable_params = [p for p in model.parameters() if p.requires_grad]

        cal_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(X_test_all[cal_mask]),
                torch.from_numpy(y_test_all[cal_mask]),
            ),
            batch_size=min(args.cal_batch_size, int(cal_mask.sum())),
            shuffle=True,
        )

        cal_opt = torch.optim.AdamW(trainable_params, lr=args.cal_lr, weight_decay=1e-2)
        cal_scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

        for _ in range(args.cal_epochs):
            model.train()
            for xb, yb in cal_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                cal_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    loss = criterion(model(xb), yb)
                cal_scaler.scale(loss).backward()
                cal_scaler.step(cal_opt)
                cal_scaler.update()

        logits_eval = predict_logits(model, X_test_all[eval_mask], args.batch_size, device)
        win_f1, trial_f1 = compute_metrics(logits_eval, y_test_all[eval_mask], tid_test_all[eval_mask])
        print(f"[{test_subj}] k={k} | win_F1={win_f1:.4f} | trial_F1={trial_f1:.4f}")
        rows.append({
            "fold": fold_idx,
            "subject": test_subj,
            "k_reps": k,
            "window_macro_f1": win_f1,
            "trial_macro_f1": trial_f1,
        })

        if k == args.export_k:
            export_logits = logits_eval
            export_y = y_test_all[eval_mask]
            export_tid = tid_test_all[eval_mask]

    print(f"    -> {test_subj} finished in {time.time() - t0:.1f}s")
    return rows, export_logits, export_y, export_tid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/results"))
    p.add_argument("--subjects", nargs="+", default=[f"S{i}" for i in range(1, 41)])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--cal-epochs", type=int, default=10)
    p.add_argument("--cal-batch-size", type=int, default=128)
    p.add_argument("--cal-lr", type=float, default=1e-4)
    p.add_argument(
        "--freeze-encoder-cal",
        action="store_true",
        help="Freeze Transformer encoder during k=1..3 calibration (linear probe on head only).",
    )
    p.add_argument("--export-k", type=int, default=3, choices=[0, 1, 2, 3])
    p.add_argument("--win-len", type=int, default=400)
    p.add_argument("--step", type=int, default=100)
    p.add_argument("--patch-size", type=int, default=40)
    p.add_argument("--embed-dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--num-classes", type=int, default=18)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Device: {device} | GPUs: {torch.cuda.device_count()} | "
        f"patch_size={args.patch_size} | cal_lr={args.cal_lr} | "
        f"freeze_encoder_cal={args.freeze_encoder_cal}"
    )

    t_load = time.time()
    mat_paths = sorted(args.data_dir.glob("S*_E1_A1.mat"))
    cache = {}
    for path in mat_paths:
        subj = path.name.split("_")[0]
        cache[subj] = load_subject_mat(path, win_len=args.win_len, step=args.step)
    print(f"[OK] Loaded & filtered {len(cache)} .mat subjects in {time.time() - t_load:.1f}s")

    logits_dir = args.out_dir / "eval_logits"
    logits_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for fold_idx, subj in enumerate(args.subjects, start=1):
        if subj not in cache:
            print(f"[SKIP] {subj} not found in {args.data_dir}")
            continue
        rows, logits, y_exp, tid_exp = train_and_calibrate_fold(fold_idx, subj, cache, args, device)
        all_rows.extend(rows)

        np.savez_compressed(
            logits_dir / f"{subj}_eval_logits.npz",
            logits=logits.astype(np.float32),
            y=y_exp.astype(np.int64),
            trial_id=tid_exp.astype(np.int64),
        )

    df = pd.DataFrame(all_rows)
    df.to_csv(args.out_dir / "loso_neural_raw.csv", index=False)

    summary = df.groupby("k_reps")[["window_macro_f1", "trial_macro_f1"]].agg(["mean", "std"]).reset_index()
    summary.to_csv(args.out_dir / "loso_neural_summary.csv", index=False)
    print("\nSummary (compare directly against Hudgins+LogReg: k=3 trial_F1 = 0.8991):")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
