"""
MyoAudit — Phase 2: Zero-Leakage Audited Trial-Level LOSO for TinyMyo
---------------------------------------------------------------------
Fixes early-stopping leakage by selecting best_epoch on an INNER
validation subject (strictly inside the 4 training subjects).
Evaluates the held-out test subject ONCE with:
  - Zero subject overlap assertion (S_train ∩ S_test = ∅)
  - Wilson 95% CI on trial-level accuracy
  - Hard-class recall (M3, M4, M5, M8)
  - Channel-shuffle negative control (trial-level)
  - SHA-256 result_manifest.json export
"""

import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import DataLoader, Dataset

from tinymyo_encoder import TinyMyoHybridClassifier

BOUNDARIES_CSV = Path("results/CSV/multisubject_trial_boundaries.csv")
NPY_DIR = Path("data/processed/filtered_npy")
RESULTS_DIR = Path("results/CSV")
AUDIT_DIR = Path("results/myoaudit_phase2_tinymyo")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

WIN_LEN = 400
STEP = 100
EPOCHS = 18
BATCH_SIZE = 256
LR = 3e-4
WEIGHT_DECAY = 1e-2
DROPOUT = 0.4
LABEL_SMOOTHING = 0.1
BASELINE_PHASE1_ACC = 0.2902
HARD_CLASSES = [3, 4, 5, 8]
SEED = 42


def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2.0 * n)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) / n) + (z**2) / (4.0 * n**2))) / denom
    return (max(0.0, center - half_width), min(1.0, center + half_width))


def load_windows_with_trials():
    df = pd.read_csv(BOUNDARIES_CSV)

    emg_cache = {}
    for s in range(1, 6):
        sig = np.load(NPY_DIR / f"S{s}_E1_filtered.npy").astype(np.float32)
        mean = sig.mean(axis=0, keepdims=True)
        std = sig.std(axis=0, keepdims=True) + 1e-6
        emg_cache[s] = (sig - mean) / std

    unique_labels = sorted(df["movement"].unique())
    label_to_idx = {lbl: idx for idx, lbl in enumerate(unique_labels)}

    X_list, y_list, s_list, t_list = [], [], [], []
    for _, row in df.iterrows():
        subj = int(str(row["subject"]).upper().replace("S", "").strip())
        if subj not in emg_cache:
            continue
        start = int(row["start_sample"])
        end = int(row["end_sample"])
        label = label_to_idx[row["movement"]]
        trial_id = int(row["trial_number"])
        sig = emg_cache[subj]
        if end > sig.shape[0] or (end - start) < WIN_LEN:
            continue
        for t in range(start, end - WIN_LEN + 1, STEP):
            X_list.append(sig[t : t + WIN_LEN].T)
            y_list.append(label)
            s_list.append(subj)
            t_list.append(trial_id)

    return (
        np.stack(X_list, axis=0).astype(np.float32),
        np.array(y_list, dtype=np.int64),
        np.array(s_list, dtype=np.int64),
        np.array(t_list, dtype=np.int64),
        unique_labels,
    )


class WindowDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def augment_emg(xb: torch.Tensor) -> torch.Tensor:
    B, C, _ = xb.shape
    gain = 1.0 + 0.15 * torch.empty(B, C, 1, device=xb.device).uniform_(-1.0, 1.0)
    xb = xb * gain + 0.05 * torch.randn_like(xb)
    shift = int(torch.randint(-20, 21, (1,)).item())
    return torch.roll(xb, shifts=shift, dims=-1) if shift != 0 else xb


def predict_trial_level(model, loader, trial_ids, device, shuffle_channels=False, rng=None):
    model.eval()
    probs_list, targets_list = [], []
    with torch.no_grad():
        for xb, yb in loader:
            if shuffle_channels:
                perm = rng.permutation(xb.shape[1])
                xb = xb[:, perm, :]
            xb = xb.to(device, non_blocking=True)
            probs = torch.softmax(model(xb), dim=1).cpu().numpy()
            probs_list.append(probs)
            targets_list.append(yb.numpy())

    probs = np.concatenate(probs_list, axis=0)
    y_true = np.concatenate(targets_list, axis=0)
    y_pred_win = probs.argmax(axis=1)

    win_acc = float(accuracy_score(y_true, y_pred_win))
    win_f1 = float(f1_score(y_true, y_pred_win, average="macro", zero_division=0))

    trial_true, trial_pred = [], []
    for tid in np.unique(trial_ids):
        mask = trial_ids == tid
        avg_prob = probs[mask].mean(axis=0)
        trial_pred.append(int(avg_prob.argmax()))
        trial_true.append(int(y_true[mask][0]))

    trial_acc = float(accuracy_score(trial_true, trial_pred))
    trial_f1 = float(f1_score(trial_true, trial_pred, average="macro", zero_division=0))
    return win_acc, win_f1, trial_acc, trial_f1, trial_true, trial_pred


def main():
    set_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    X, y, subjects, trial_ids, unique_labels = load_windows_with_trials()
    num_classes = len(unique_labels)
    chance_level = 1.0 / num_classes
    unique_subjects = sorted(np.unique(subjects).tolist())
    print(f"Loaded X={X.shape}, classes={num_classes}, subjects={unique_subjects}\n")

    rows = []
    all_trial_true, all_trial_pred, all_trial_pred_shuf = [], [], []

    for test_subj in unique_subjects:
        t0 = time.time()
        train_pool = [s for s in unique_subjects if s != test_subj]
        # Inner validation subject strictly from training pool (no test peeking!)
        val_subj = train_pool[0]
        inner_train_subjs = train_pool[1:]

        assert test_subj not in train_pool, "DATA LEAKAGE: test_subj in train_pool!"
        assert val_subj != test_subj, "DATA LEAKAGE: val_subj == test_subj!"

        print(f"=== LOSO Fold: TEST=S{test_subj} | INNER_VAL=S{val_subj} | TRAIN={inner_train_subjs} ===")

        tr_mask = np.isin(subjects, inner_train_subjs)
        va_mask = subjects == val_subj
        te_mask = subjects == test_subj

        tr_loader = DataLoader(WindowDataset(X[tr_mask], y[tr_mask]), batch_size=BATCH_SIZE, shuffle=True, pin_memory=torch.cuda.is_available())
        va_loader = DataLoader(WindowDataset(X[va_mask], y[va_mask]), batch_size=BATCH_SIZE, shuffle=False, pin_memory=torch.cuda.is_available())
        te_loader = DataLoader(WindowDataset(X[te_mask], y[te_mask]), batch_size=BATCH_SIZE, shuffle=False, pin_memory=torch.cuda.is_available())

        model = TinyMyoHybridClassifier(
            in_channels=X.shape[1],
            seq_len=X.shape[2],
            embed_dim=64,
            num_heads=4,
            num_layers=2,
            num_classes=num_classes,
            dropout=DROPOUT,
        ).to(device)

        criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

        best_val_acc, best_ep, best_state = -1.0, 0, None

        for ep in range(1, EPOCHS + 1):
            model.train()
            for xb, yb in tr_loader:
                xb = augment_emg(xb.to(device, non_blocking=True))
                yb = yb.to(device, non_blocking=True)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()
            scheduler.step()

            # Early stopping strictly on INNER validation subject
            _, _, val_tr_acc, _, _, _ = predict_trial_level(model, va_loader, trial_ids[va_mask], device)
            if val_tr_acc > best_val_acc:
                best_val_acc, best_ep = val_tr_acc, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Load best inner-val checkpoint & evaluate held-out test subject ONCE
        model.load_state_dict(best_state)
        win_acc, win_f1, te_acc, te_f1, te_true, te_pred = predict_trial_level(
            model, te_loader, trial_ids[te_mask], device
        )
        _, _, shuf_acc, _, _, shuf_pred = predict_trial_level(
            model, te_loader, trial_ids[te_mask], device, shuffle_channels=True, rng=rng
        )

        all_trial_true.extend(te_true)
        all_trial_pred.extend(te_pred)
        all_trial_pred_shuf.extend(shuf_pred)

        elapsed = time.time() - t0
        rows.append(
            {
                "test_subject": f"S{test_subj}",
                "inner_val_subject": f"S{val_subj}",
                "best_epoch_inner_val": best_ep,
                "win_acc": round(win_acc, 4),
                "win_f1": round(win_f1, 4),
                "trial_acc": round(te_acc, 4),
                "trial_f1": round(te_f1, 4),
                "shuffled_control_acc": round(shuf_acc, 4),
                "seconds": round(elapsed, 1),
            }
        )
        print(
            f"  -> S{test_subj} (ckpt ep {best_ep} from S{val_subj}): "
            f"win={win_acc*100:.2f}% | trial={te_acc*100:.2f}% (f1={te_f1*100:.2f}%) | "
            f"shuf={shuf_acc*100:.2f}% [{elapsed:.1f}s]"
        )

    all_true = np.array(all_trial_true)
    all_pred = np.array(all_trial_pred)
    all_shuf = np.array(all_trial_pred_shuf)

    n_total = len(all_true)
    n_correct = int(np.sum(all_true == all_pred))
    overall_acc = float(accuracy_score(all_true, all_pred))
    overall_f1 = float(f1_score(all_true, all_pred, average="macro", zero_division=0))
    overall_shuf = float(accuracy_score(all_true, all_shuf))
    ci_low, ci_high = wilson_ci(n_correct, n_total)

    per_class_rec = recall_score(all_true, all_pred, labels=list(range(num_classes)), average=None, zero_division=0)
    class_recall_map = {int(unique_labels[i]): round(float(r), 4) for i, r in enumerate(per_class_rec)}
    hard_recalls = {f"M{c}": class_recall_map.get(c, None) for c in HARD_CLASSES}

    df = pd.DataFrame(rows)
    csv_out = RESULTS_DIR / "tinymyo_trial_level_loso_audited.csv"
    df.to_csv(csv_out, index=False)

    manifest = {
        "project": "MyoAudit",
        "phase": "Phase 2 - Audited TinyMyo Trial-Level LOSO (No Early-Stopping Leakage)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "device": str(device)},
        "input_dataset": {"boundaries_csv": str(BOUNDARIES_CSV), "boundaries_sha256": sha256_file(BOUNDARIES_CSV)},
        "protocol": {
            "split_strategy": "Nested LOSO (inner validation subject for early stopping)",
            "zero_leakage_assertion": "PASSED",
            "scaling": "Per-subject Z-score normalization",
            "epochs": EPOCHS,
            "seed": SEED,
        },
        "metrics": {
            "overall_trial_accuracy": round(overall_acc, 4),
            "wilson_95_ci": [round(ci_low, 4), round(ci_high, 4)],
            "overall_trial_macro_f1": round(overall_f1, 4),
            "delta_vs_phase1_rf_pp": round((overall_acc - BASELINE_PHASE1_ACC) * 100, 2),
            "chance_level": round(chance_level, 4),
            "channel_shuffle_control_accuracy": round(overall_shuf, 4),
            "negative_control_passed": bool(overall_shuf < chance_level + 0.10),
            "hard_class_recalls": hard_recalls,
            "per_class_recall": {f"M{k}": v for k, v in class_recall_map.items()},
        },
        "folds": rows,
    }

    manifest_path = AUDIT_DIR / "result_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n" + "=" * 65)
    print("MyoAudit Phase 2 — Audited TinyMyo LOSO Complete")
    print("=" * 65)
    print(f"Trial Accuracy   : {overall_acc*100:.2f}%  (Wilson 95% CI: [{ci_low*100:.2f}%, {ci_high*100:.2f}%])")
    print(f"Trial Macro-F1   : {overall_f1*100:.2f}%")
    print(f"Delta vs Phase 1 : {(overall_acc - BASELINE_PHASE1_ACC)*100:+.2f} pp (vs {BASELINE_PHASE1_ACC*100:.2f}%)")
    print(f"Hard Classes     : {hard_recalls}")
    print(f"Shuffle Control  : {overall_shuf*100:.2f}%  (chance = {chance_level*100:.2f}%) -> {'PASSED' if manifest['metrics']['negative_control_passed'] else 'WARNING'}")
    print(f"CSV saved        : {csv_out}")
    print(f"Manifest saved   : {manifest_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()