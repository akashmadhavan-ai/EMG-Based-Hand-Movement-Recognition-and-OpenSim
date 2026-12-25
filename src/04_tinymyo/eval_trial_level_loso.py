import csv
import hashlib
import json
import math
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

# =============================================================================
# Configuration (MyoAudit Phase 2 — Nested LOSO with Warmup & Boundaries CSV)
# =============================================================================
NPY_DIR = Path("data/processed/filtered_npy")
BOUNDARIES_CSV = Path("results/CSV/multisubject_trial_boundaries.csv")

SUMMARY_CSV = Path("results/CSV/tinymyo_trial_level_loso_audited.csv")
TRIAL_PREDS_CSV = Path("results/CSV/tinymyo_trial_predictions_audited.csv")
MANIFEST_PATH = Path("results/myoaudit_phase2_tinymyo/result_manifest.json")

SUBJECTS = [1, 2, 3, 4, 5]
NUM_CLASSES = 17
WINDOW_SIZE = 400
STEP_SIZE = 200
BATCH_SIZE = 128
EPOCHS = 18
WARMUP_EPOCHS = 5      # Prevents early halting at epoch 2 (seen in S1/S2)
PATIENCE = 6           # Early stop if inner-val doesn't improve after warmup
LR = 1e-3
SEED = 42
PHASE1_RF_TRIAL_ACC = 0.2902
HARD_CLASSES = ["M3", "M4", "M5", "M8"]


# =============================================================================
# Reproducibility & Helpers
# =============================================================================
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


def wilson_95_ci(k: int, n: int, z: float = 1.959964):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def parse_subject_id(val) -> int:
    s = str(val).strip().upper()
    return int(s[1:]) if s.startswith("S") else int(s)


def parse_label_id(val) -> int:
    s = str(val).strip().upper()
    return int(s[1:]) - 1 if s.startswith("M") else int(s) - 1


def find_col(df: pd.DataFrame, candidates):
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise KeyError(f"None of {candidates} found in {BOUNDARIES_CSV}. Available: {list(df.columns)}")


# =============================================================================
# Data Loading via multisubject_trial_boundaries.csv (No *_labels.npy Needed)
# =============================================================================
def load_windows_with_trials():
    """Load filtered sEMG .npy signals and slice trials using multisubject_trial_boundaries.csv."""
    if not BOUNDARIES_CSV.exists():
        raise FileNotFoundError(f"Missing boundaries CSV: {BOUNDARIES_CSV}")

    df = pd.read_csv(BOUNDARIES_CSV)
    subj_col = find_col(df, ["subject", "subject_id", "subj"])
    start_col = find_col(df, ["start_idx", "start", "start_sample", "onset"])
    end_col = find_col(df, ["end_idx", "end", "end_sample", "offset"])
    lbl_col = find_col(df, ["label", "movement", "class", "gesture", "movement_id"])
    trial_col = None
    for cand in ["trial_id", "trial", "rep", "repetition"]:
        if cand in [c.lower() for c in df.columns]:
            trial_col = find_col(df, [cand])
            break

    X_list, y_list, subj_list, trial_list = [], [], [], []

    for s in SUBJECTS:
        npy_path = NPY_DIR / f"S{s}_E1_filtered.npy"
        if not npy_path.exists():
            raise FileNotFoundError(f"Missing signal file: {npy_path}")

        sig = np.load(npy_path).astype(np.float32)
        if sig.shape[0] == 12 and sig.shape[1] != 12:
            sig = sig.T  # ensure (T, C)

        # Per-subject Z-score normalization (leak-free across subjects)
        mean = sig.mean(axis=0, keepdims=True)
        std = sig.std(axis=0, keepdims=True) + 1e-8
        sig = (sig - mean) / std

        sub_df = df[df[subj_col].apply(parse_subject_id) == s].reset_index(drop=True)
        for row_idx, row in sub_df.iterrows():
            start_i = int(row[start_col])
            end_i = min(int(row[end_col]), sig.shape[0])
            label_0 = parse_label_id(row[lbl_col])
            if label_0 < 0 or label_0 >= NUM_CLASSES:
                continue

            tid = int(row[trial_col]) if trial_col else (s * 1000 + row_idx)
            # Ensure unique trial ID across subjects if trial_col repeats (e.g., 1..102)
            global_tid = s * 10000 + tid if tid < 10000 else tid

            seg = sig[start_i:end_i]
            if seg.shape[0] < WINDOW_SIZE:
                continue

            for w_start in range(0, seg.shape[0] - WINDOW_SIZE + 1, STEP_SIZE):
                win = seg[w_start:w_start + WINDOW_SIZE].T  # (C, W)
                X_list.append(win)
                y_list.append(label_0)
                subj_list.append(s)
                trial_list.append(global_tid)

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.int64)
    subjects = np.array(subj_list, dtype=np.int64)
    trial_ids = np.array(trial_list, dtype=np.int64)
    unique_labels = np.unique(y)
    return X, y, subjects, trial_ids, unique_labels


# =============================================================================
# TinyMyo-Inspired Lightweight Transformer/Conv Architecture
# =============================================================================
class TinyMyoNet(nn.Module):
    def __init__(self, in_channels: int = 12, num_classes: int = 17,
                 d_model: int = 64, nhead: int = 4, num_layers: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        self.patch_embed = nn.Sequential(
            nn.Conv1d(in_channels, d_model, kernel_size=20, stride=20),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x):
        z = self.patch_embed(x).transpose(1, 2)
        z = self.transformer(z)
        return self.head(z.mean(dim=1))


# =============================================================================
# Evaluation & Trial-Level Majority Voting
# =============================================================================
def predict_windows(model, X_np, device, batch_size=256):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_np), batch_size):
            xb = torch.from_numpy(X_np[i:i + batch_size]).to(device)
            logits = model(xb)
            preds.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def aggregate_trials(y_true_win, y_pred_win, trial_ids):
    uniq_tids = np.unique(trial_ids)
    yt_trials, yp_trials = [], []
    for tid in uniq_tids:
        mask = trial_ids == tid
        yt_vals, yt_cnts = np.unique(y_true_win[mask], return_counts=True)
        yp_vals, yp_cnts = np.unique(y_pred_win[mask], return_counts=True)
        yt_trials.append(int(yt_vals[np.argmax(yt_cnts)]))
        yp_trials.append(int(yp_vals[np.argmax(yp_cnts)]))
    return uniq_tids, np.array(yt_trials), np.array(yp_trials)


# =============================================================================
# Main Nested LOSO Audit Loop
# =============================================================================
def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    X, y, subjects, trial_ids, unique_labels = load_windows_with_trials()
    print(f"Loaded X={X.shape}, classes={len(unique_labels)}, subjects={SUBJECTS}\n")

    fold_rows = []
    trial_pred_rows = []
    all_yt_trial, all_yp_trial = [], []
    all_shuf_acc = []

    for test_s in SUBJECTS:
        inner_val_s = 2 if test_s == 1 else 1
        train_s = [s for s in SUBJECTS if s != test_s and s != inner_val_s]
        assert test_s not in train_s and test_s != inner_val_s, "Zero-leakage assertion failed!"

        print(f"=== LOSO Fold: TEST=S{test_s} | INNER_VAL=S{inner_val_s} | TRAIN={train_s} ===")
        t0 = time.time()

        tr_mask = np.isin(subjects, train_s)
        va_mask = subjects == inner_val_s
        te_mask = subjects == test_s

        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(X[tr_mask]), torch.from_numpy(y[tr_mask])),
            batch_size=BATCH_SIZE, shuffle=True, drop_last=False
        )

        set_seed(SEED + test_s)
        model = TinyMyoNet(in_channels=X.shape[1], num_classes=NUM_CLASSES).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
        criterion = nn.CrossEntropyLoss()

        best_val_acc = -1.0
        best_epoch = 0
        best_state = None
        no_improve = 0

        for epoch in range(1, EPOCHS + 1):
            model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()

            va_preds = predict_windows(model, X[va_mask], device)
            va_acc = accuracy_score(y[va_mask], va_preds)

            if epoch >= WARMUP_EPOCHS:
                if va_acc > best_val_acc:
                    best_val_acc = va_acc
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= PATIENCE:
                        print(f"    Early stopping at epoch {epoch} (best={best_epoch})")
                        break

        if best_state is None:
            best_epoch = EPOCHS
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        te_win_preds = predict_windows(model, X[te_mask], device)
        win_acc = accuracy_score(y[te_mask], te_win_preds)
        win_f1 = f1_score(y[te_mask], te_win_preds, average="macro", zero_division=0)

        tids, yt_t, yp_t = aggregate_trials(y[te_mask], te_win_preds, trial_ids[te_mask])
        trial_acc = accuracy_score(yt_t, yp_t)
        trial_f1 = f1_score(yt_t, yp_t, average="macro", zero_division=0)

        for tid, yt, yp in zip(tids, yt_t, yp_t):
            trial_pred_rows.append({
                "test_subject": f"S{test_s}",
                "inner_val_subject": f"S{inner_val_s}",
                "best_epoch_inner_val": best_epoch,
                "trial_id": int(tid),
                "y_true": f"M{int(yt) + 1}",
                "y_pred": f"M{int(yp) + 1}",
                "correct": int(yt == yp),
            })

        rng = np.random.default_rng(SEED + test_s)
        perm = rng.permutation(X.shape[1])
        X_shuf = X[te_mask][:, perm, :]
        shuf_win_preds = predict_windows(model, X_shuf, device)
        _, yt_s, yp_s = aggregate_trials(y[te_mask], shuf_win_preds, trial_ids[te_mask])
        shuf_acc = accuracy_score(yt_s, yp_s)

        elapsed = round(time.time() - t0, 1)
        print(f"  -> S{test_s} (ckpt ep {best_epoch} from S{inner_val_s}): "
              f"win={win_acc:.2%} | trial={trial_acc:.2%} (f1={trial_f1:.2%}) | "
              f"shuf={shuf_acc:.2%} [{elapsed}s]")

        fold_rows.append({
            "test_subject": f"S{test_s}",
            "inner_val_subject": f"S{inner_val_s}",
            "best_epoch_inner_val": best_epoch,
            "win_acc": round(float(win_acc), 4),
            "win_f1": round(float(win_f1), 4),
            "trial_acc": round(float(trial_acc), 4),
            "trial_f1": round(float(trial_f1), 4),
            "shuffled_control_acc": round(float(shuf_acc), 4),
            "seconds": elapsed,
        })
        all_yt_trial.extend(yt_t.tolist())
        all_yp_trial.extend(yp_t.tolist())
        all_shuf_acc.append(shuf_acc)

    all_yt_trial = np.array(all_yt_trial)
    all_yp_trial = np.array(all_yp_trial)
    n_trials = len(all_yt_trial)
    n_correct = int((all_yt_trial == all_yp_trial).sum())
    overall_acc = n_correct / n_trials
    ci_low, ci_high = wilson_95_ci(n_correct, n_trials)
    overall_f1 = f1_score(all_yt_trial, all_yp_trial, average="macro", zero_division=0)
    delta_pp = round((overall_acc - PHASE1_RF_TRIAL_ACC) * 100.0, 2)
    mean_shuf = float(np.mean(all_shuf_acc))
    chance = 1.0 / NUM_CLASSES
    neg_passed = bool(mean_shuf < overall_acc - 0.10)

    recalls = recall_score(
        all_yt_trial, all_yp_trial, labels=list(range(NUM_CLASSES)), average=None, zero_division=0
    )
    per_class_recall = {f"M{i+1}": round(float(recalls[i]), 4) for i in range(NUM_CLASSES)}
    hard_recalls = {c: per_class_recall[c] for c in HARD_CLASSES}

    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["test_subject", "inner_val_subject", "best_epoch_inner_val",
                        "win_acc", "win_f1", "trial_acc", "trial_f1",
                        "shuffled_control_acc", "seconds"],
        )
        writer.writeheader()
        writer.writerows(fold_rows)

    with open(TRIAL_PREDS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["test_subject", "inner_val_subject", "best_epoch_inner_val",
                        "trial_id", "y_true", "y_pred", "correct"],
        )
        writer.writeheader()
        writer.writerows(trial_pred_rows)

    manifest = {
        "project": "MyoAudit",
        "phase": "Phase 2 - Audited TinyMyo Trial-Level LOSO (Warmup + Per-Trial Export)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "device": str(device),
        },
        "input_dataset": {
            "boundaries_csv": str(BOUNDARIES_CSV),
            "boundaries_sha256": sha256_file(BOUNDARIES_CSV),
        },
        "protocol": {
            "split_strategy": "Nested LOSO (inner validation subject for early stopping)",
            "zero_leakage_assertion": "PASSED",
            "scaling": "Per-subject Z-score normalization",
            "epochs": EPOCHS,
            "warmup_epochs": WARMUP_EPOCHS,
            "patience": PATIENCE,
            "seed": SEED,
        },
        "metrics": {
            "overall_trial_accuracy": round(overall_acc, 4),
            "wilson_95_ci": [ci_low, ci_high],
            "overall_trial_macro_f1": round(float(overall_f1), 4),
            "delta_vs_phase1_rf_pp": delta_pp,
            "chance_level": round(chance, 4),
            "channel_shuffle_control_accuracy": round(mean_shuf, 4),
            "negative_control_passed": neg_passed,
            "hard_class_recalls": hard_recalls,
            "per_class_recall": per_class_recall,
        },
        "folds": fold_rows,
    }

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 65)
    print("MyoAudit Phase 2 — Audited TinyMyo LOSO Complete")
    print("=" * 65)
    print(f"Trial Accuracy   : {overall_acc:.2%}  (Wilson 95% CI: [{ci_low:.2%}, {ci_high:.2%}])")
    print(f"Trial Macro-F1   : {overall_f1:.2%}")
    print(f"Delta vs Phase 1 : {delta_pp:+.2f} pp (vs {PHASE1_RF_TRIAL_ACC:.2%})")
    print(f"Hard Classes     : {hard_recalls}")
    print(f"Shuffle Control  : {mean_shuf:.2%}  (chance = {chance:.2%}) -> {'PASSED' if neg_passed else 'FAILED'}")
    print(f"Summary CSV      : {SUMMARY_CSV}")
    print(f"Per-Trial CSV    : {TRIAL_PREDS_CSV} ({n_trials} trials)")
    print(f"Manifest saved   : {MANIFEST_PATH}")
    print("=" * 65)


if __name__ == "__main__":
    main()