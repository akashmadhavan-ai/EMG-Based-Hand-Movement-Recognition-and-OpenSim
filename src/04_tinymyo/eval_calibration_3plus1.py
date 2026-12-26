import csv
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, TensorDataset

# =============================================================================
# Config (Locked Stage 2 Protocol)
# =============================================================================
NPY_DIR = Path("data/processed/filtered_npy")
BOUNDARIES_CSV = Path("results/CSV/multisubject_trial_boundaries.csv")
OUT_DIR = Path("results/stage2_calibration_3plus1")

SUBJECTS = [1, 2, 3, 4, 5]
NUM_CLASSES = 17
WINDOW_SIZE = 400
STEP_SIZE = 100
BATCH_SIZE = 128

BASE_EPOCHS = 18
WARMUP_EPOCHS = 5
PATIENCE = 6
BASE_LR = 1e-3

SEEDS = [42, 43, 44]
K_VALUES = [0, 1, 2, 3]
TEST_REPS = {4, 5, 6}

# Rehearsed on inner_val_s only (never tuned on test_s)
CALIB_LR_GRID = [1e-3, 3e-4]
CALIB_EPOCH_GRID = [5, 10, 20]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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
# Raw Signal Loading (NO normalization here — fit on 3 train subjects later)
# =============================================================================
def load_raw_windows():
    df = pd.read_csv(BOUNDARIES_CSV)
    subj_col = find_col(df, ["subject", "subject_id", "subj"])
    start_col = find_col(df, ["start_idx", "start", "start_sample", "onset"])
    end_col = find_col(df, ["end_idx", "end", "end_sample", "offset"])
    lbl_col = find_col(df, ["label", "movement", "class", "gesture", "movement_id"])
    rep_col = find_col(df, ["rep", "repetition", "trial", "trial_id"])

    X_list, y_list, subj_list, rep_list, tid_list = [], [], [], [], []

    for s in SUBJECTS:
        npy_path = NPY_DIR / f"S{s}_E1_filtered.npy"
        sig = np.load(npy_path).astype(np.float32)
        if sig.shape[0] == 12 and sig.shape[1] != 12:
            sig = sig.T  # (T, C)

        sub_df = df[df[subj_col].apply(parse_subject_id) == s].reset_index(drop=True)
        for row_idx, row in sub_df.iterrows():
            start_i = int(row[start_col])
            end_i = min(int(row[end_col]), sig.shape[0])
            label_0 = parse_label_id(row[lbl_col])
            if label_0 < 0 or label_0 >= NUM_CLASSES:
                continue

            rep_val = int(row[rep_col])
            global_tid = s * 10000 + (label_0 + 1) * 100 + rep_val

            seg = sig[start_i:end_i]
            if seg.shape[0] < WINDOW_SIZE:
                continue

            for w_start in range(0, seg.shape[0] - WINDOW_SIZE + 1, STEP_SIZE):
                win = seg[w_start:w_start + WINDOW_SIZE].T  # (C, W)
                X_list.append(win)
                y_list.append(label_0)
                subj_list.append(s)
                rep_list.append(rep_val)
                tid_list.append(global_tid)

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.int64)
    subjects = np.array(subj_list, dtype=np.int64)
    reps = np.array(rep_list, dtype=np.int64)
    trial_ids = np.array(tid_list, dtype=np.int64)

    assert np.array_equal(np.unique(y), np.arange(NUM_CLASSES)), f"Unexpected labels: {np.unique(y)}"
    assert np.array_equal(np.unique(reps), np.arange(1, 7)), f"Unexpected reps: {np.unique(reps)}"
    return X, y, subjects, reps, trial_ids


def extract_rms_mav(X_np: np.ndarray) -> np.ndarray:
    """Compute RMS and MAV per channel for RF/LDA baselines. Input: (N, C, W)."""
    rms = np.sqrt(np.mean(X_np ** 2, axis=2) + 1e-8)
    mav = np.mean(np.abs(X_np), axis=2)
    return np.concatenate([rms, mav], axis=1)


def compute_train_stats(X_train: np.ndarray):
    """Per-channel mean/std computed strictly on the 3 training subjects."""
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True) + 1e-8
    return mean, std


def apply_norm(X_np: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X_np - mean) / std


# =============================================================================
# Model & Evaluation Helpers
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


def predict_windows(model, X_np, device, batch_size=256):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_np), batch_size):
            xb = torch.from_numpy(X_np[i:i + batch_size]).to(device)
            preds.append(model(xb).argmax(dim=1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def trial_accuracy(y_true_win, y_pred_win, trial_ids):
    uniq_tids = np.unique(trial_ids)
    yt_t, yp_t = [], []
    for tid in uniq_tids:
        m = trial_ids == tid
        yt_v, yt_c = np.unique(y_true_win[m], return_counts=True)
        yp_v, yp_c = np.unique(y_pred_win[m], return_counts=True)
        yt_t.append(int(yt_v[np.argmax(yt_c)]))
        yp_t.append(int(yp_v[np.argmax(yp_c)]))
    return float(accuracy_score(yt_t, yp_t))


def clone_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def finetune_head(base_state, X_calib, y_calib, lr, epochs, device, seed):
    set_seed(seed)
    model = TinyMyoNet(in_channels=X_calib.shape[1], num_classes=NUM_CLASSES).to(device)
    model.load_state_dict({k: v.to(device) for k, v in base_state.items()})

    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("head.")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_calib), torch.from_numpy(y_calib)),
        batch_size=min(BATCH_SIZE, len(X_calib)), shuffle=True
    )

    for _ in range(epochs):
        model.train()
        model.patch_embed.eval()
        model.transformer.eval()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
    return model


def train_base_k0(X_tr, y_tr, X_va, y_va, device, seed):
    set_seed(seed)
    model = TinyMyoNet(in_channels=X_tr.shape[1], num_classes=NUM_CLASSES).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=1e-2)
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=BATCH_SIZE, shuffle=True
    )

    best_acc = -1.0
    best_state = None
    no_imp = 0

    for ep in range(1, BASE_EPOCHS + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()

        va_acc = accuracy_score(y_va, predict_windows(model, X_va, device))
        if ep >= WARMUP_EPOCHS:
            if va_acc > best_acc:
                best_acc = va_acc
                best_state = clone_state(model)
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= PATIENCE:
                    break

    if best_state is None:
        best_state = clone_state(model)
    return best_state


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Stage 2 (3+1+1 Calibration) on {device} | seeds={SEEDS} | k={K_VALUES}")

    X_raw, y, subjects, reps, trial_ids = load_raw_windows()
    rows = []

    for test_s in SUBJECTS:
        inner_val_s = 2 if test_s == 1 else 1
        train_s = [s for s in SUBJECTS if s != test_s and s != inner_val_s]
        assert len(train_s) == 3 and test_s not in train_s and test_s != inner_val_s

        tr_mask = np.isin(subjects, train_s)
        va_mask = subjects == inner_val_s
        te_mask = subjects == test_s

        # 1. Fit Z-score strictly on the 3 training subjects
        mean, std = compute_train_stats(X_raw[tr_mask])
        X_tr = apply_norm(X_raw[tr_mask], mean, std)
        X_va = apply_norm(X_raw[va_mask], mean, std)
        X_te = apply_norm(X_raw[te_mask], mean, std)

        # Fixed test reps {4, 5, 6}
        va_test_m = np.isin(reps[va_mask], list(TEST_REPS))
        te_test_m = np.isin(reps[te_mask], list(TEST_REPS))

        # Classical feature matrices (from normalized windows)
        F_tr = extract_rms_mav(X_tr)
        F_te = extract_rms_mav(X_te)

        print(f"\n=== TEST=S{test_s} | VAL=S{inner_val_s} | TRAIN={train_s} ===")

        for seed in SEEDS:
            # Train k=0 base model on 3 train subjects (early stop on val subject)
            base_state = train_base_k0(X_tr, y[tr_mask], X_va, y[va_mask], device, seed)

            # Evaluate k=0 (zero data from test subject, including normalization)
            m0 = TinyMyoNet(in_channels=X_tr.shape[1], num_classes=NUM_CLASSES).to(device)
            m0.load_state_dict({k: v.to(device) for k, v in base_state.items()})
            preds_te0 = predict_windows(m0, X_te[te_test_m], device)
            acc_nn0 = trial_accuracy(y[te_mask][te_test_m], preds_te0, trial_ids[te_mask][te_test_m])

            # Baselines k=0
            rf0 = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
            rf0.fit(F_tr, y[tr_mask])
            acc_rf0 = trial_accuracy(y[te_mask][te_test_m], rf0.predict(F_te[te_test_m]), trial_ids[te_mask][te_test_m])

            lda0 = LinearDiscriminantAnalysis()
            lda0.fit(F_tr, y[tr_mask])
            acc_lda0 = trial_accuracy(y[te_mask][te_test_m], lda0.predict(F_te[te_test_m]), trial_ids[te_mask][te_test_m])

            rows.append({
                "test_subject": f"S{test_s}", "val_subject": f"S{inner_val_s}",
                "seed": seed, "k": 0, "best_lr": 0.0, "best_epochs": 0,
                "tinymyo_trial_acc": round(acc_nn0, 4),
                "rf_trial_acc": round(acc_rf0, 4),
                "lda_trial_acc": round(acc_lda0, 4),
            })

            # k = 1, 2, 3 (rehearse lr/epochs on inner_val_s, then freeze for test_s)
            for k in [1, 2, 3]:
                calib_reps = list(range(1, k + 1))
                va_cal_m = np.isin(reps[va_mask], calib_reps)
                te_cal_m = np.isin(reps[te_mask], calib_reps)

                best_score, best_lr, best_ep = -1.0, CALIB_LR_GRID[0], CALIB_EPOCH_GRID[0]
                for lr in CALIB_LR_GRID:
                    for ep in CALIB_EPOCH_GRID:
                        mk_val = finetune_head(
                            base_state, X_va[va_cal_m], y[va_mask][va_cal_m],
                            lr, ep, device, seed + k
                        )
                        p_va = predict_windows(mk_val, X_va[va_test_m], device)
                        sc = trial_accuracy(y[va_mask][va_test_m], p_va, trial_ids[va_mask][va_test_m])
                        if sc > best_score:
                            best_score, best_lr, best_ep = sc, lr, ep

                # Freeze (best_lr, best_ep) and adapt on test subject's reps 1..k
                mk_te = finetune_head(
                    base_state, X_te[te_cal_m], y[te_mask][te_cal_m],
                    best_lr, best_ep, device, seed + k
                )
                p_te = predict_windows(mk_te, X_te[te_test_m], device)
                acc_nn = trial_accuracy(y[te_mask][te_test_m], p_te, trial_ids[te_mask][te_test_m])

                # Baselines: add test subject's k reps to training data
                F_tr_k = np.vstack([F_tr, F_te[te_cal_m]])
                y_tr_k = np.concatenate([y[tr_mask], y[te_mask][te_cal_m]])

                rf_k = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
                rf_k.fit(F_tr_k, y_tr_k)
                acc_rf = trial_accuracy(y[te_mask][te_test_m], rf_k.predict(F_te[te_test_m]), trial_ids[te_mask][te_test_m])

                lda_k = LinearDiscriminantAnalysis()
                lda_k.fit(F_tr_k, y_tr_k)
                acc_lda = trial_accuracy(y[te_mask][te_test_m], lda_k.predict(F_te[te_test_m]), trial_ids[te_mask][te_test_m])

                rows.append({
                    "test_subject": f"S{test_s}", "val_subject": f"S{inner_val_s}",
                    "seed": seed, "k": k, "best_lr": best_lr, "best_epochs": best_ep,
                    "tinymyo_trial_acc": round(acc_nn, 4),
                    "rf_trial_acc": round(acc_rf, 4),
                    "lda_trial_acc": round(acc_lda, 4),
                })

    # Save raw per-(subject, seed, k) CSV
    raw_csv = OUT_DIR / "calibration_raw_results.csv"
    with open(raw_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    df_res = pd.DataFrame(rows)
    # Average across 3 seeds within each subject
    subj_avg = df_res.groupby(["test_subject", "k"], as_index=False)[
        ["tinymyo_trial_acc", "rf_trial_acc", "lda_trial_acc"]
    ].mean()
    subj_csv = OUT_DIR / "calibration_per_subject_mean.csv"
    subj_avg.to_csv(subj_csv, index=False)

    # Overall mean across the 5 subjects
    overall = subj_avg.groupby("k", as_index=False)[
        ["tinymyo_trial_acc", "rf_trial_acc", "lda_trial_acc"]
    ].mean()

    print("\n" + "=" * 65)
    print("STAGE 2 COMPLETE — Mean Trial Accuracy on Fixed Reps {4, 5, 6}")
    print("=" * 65)
    print(overall.to_string(index=False))
    print(f"\nSaved: {raw_csv}")
    print(f"Saved: {subj_csv}")

    manifest = {
        "stage": "Stage 2 - 3+1+1 Calibration Experiment",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "split": "3 train + 1 val + 1 test subject",
            "test_reps_fixed": sorted(list(TEST_REPS)),
            "k_values": K_VALUES,
            "normalization": "Z-score fit strictly on 3 training subjects, fixed for all k",
            "adaptation": "Head-only fine-tuning from same k=0 checkpoint",
            "tuning": "lr/epochs rehearsed on inner_val_s only, frozen for test_s",
            "seeds": SEEDS,
        },
        "summary_by_k": overall.to_dict(orient="records"),
    }
    with open(OUT_DIR / "calibration_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
