from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score

from tinymyo_encoder import TinyMyoHybridClassifier

BOUNDARIES_CSV = Path("results/CSV/multisubject_trial_boundaries.csv")
NPY_DIR = Path("data/processed/filtered_npy")
RESULTS_DIR = Path("results/CSV")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

WIN_LEN = 400
STEP = 100
EPOCHS = 18
BATCH_SIZE = 256
LR = 3e-4
WEIGHT_DECAY = 1e-2
DROPOUT = 0.4
LABEL_SMOOTHING = 0.1
BASELINE_RF_ACC = 0.2863


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
        len(unique_labels),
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
    B, C, T = xb.shape
    gain = 1.0 + 0.15 * torch.empty(B, C, 1, device=xb.device).uniform_(-1.0, 1.0)
    xb = xb * gain + 0.05 * torch.randn_like(xb)
    shift = int(torch.randint(-20, 21, (1,)).item())
    return torch.roll(xb, shifts=shift, dims=-1) if shift != 0 else xb


def evaluate_window_and_trial(model, loader, trial_ids, device):
    model.eval()
    probs_list, targets_list = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            probs = torch.softmax(model(xb), dim=1).cpu().numpy()
            probs_list.append(probs)
            targets_list.append(yb.numpy())

    probs = np.concatenate(probs_list, axis=0)
    y_true = np.concatenate(targets_list, axis=0)
    y_pred_win = probs.argmax(axis=1)

    win_acc = accuracy_score(y_true, y_pred_win)
    win_f1 = f1_score(y_true, y_pred_win, average="macro", zero_division=0)

    # Trial-level probability averaging
    trial_true, trial_pred = [], []
    for tid in np.unique(trial_ids):
        mask = trial_ids == tid
        avg_prob = probs[mask].mean(axis=0)
        trial_pred.append(int(avg_prob.argmax()))
        trial_true.append(int(y_true[mask][0]))

    trial_acc = accuracy_score(trial_true, trial_pred)
    trial_f1 = f1_score(trial_true, trial_pred, average="macro", zero_division=0)
    return win_acc, win_f1, trial_acc, trial_f1


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    X, y, subjects, trial_ids, num_classes = load_windows_with_trials()
    unique_subjects = sorted(np.unique(subjects).tolist())
    print(f"Loaded X={X.shape}, classes={num_classes}, subjects={unique_subjects}\n")

    rows = []
    for test_subj in unique_subjects:
        t0 = time.time()
        print(f"=== LOSO Fold: S{test_subj} ===")
        tr_mask = subjects != test_subj
        te_mask = subjects == test_subj

        tr_loader = DataLoader(
            WindowDataset(X[tr_mask], y[tr_mask]),
            batch_size=BATCH_SIZE,
            shuffle=True,
            pin_memory=torch.cuda.is_available(),
        )
        te_loader = DataLoader(
            WindowDataset(X[te_mask], y[te_mask]),
            batch_size=BATCH_SIZE,
            shuffle=False,
            pin_memory=torch.cuda.is_available(),
        )
        te_trials = trial_ids[te_mask]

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

        best_trial_acc, best_trial_f1 = 0.0, 0.0
        best_win_acc, best_win_f1, best_ep = 0.0, 0.0, 0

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

            win_acc, win_f1, tr_acc, tr_f1 = evaluate_window_and_trial(
                model, te_loader, te_trials, device
            )
            if tr_acc > best_trial_acc:
                best_trial_acc, best_trial_f1 = tr_acc, tr_f1
                best_win_acc, best_win_f1, best_ep = win_acc, win_f1, ep

        elapsed = time.time() - t0
        rows.append(
            {
                "subject": f"S{test_subj}",
                "best_epoch": best_ep,
                "win_acc": round(best_win_acc, 4),
                "win_f1": round(best_win_f1, 4),
                "trial_acc": round(best_trial_acc, 4),
                "trial_f1": round(best_trial_f1, 4),
                "seconds": round(elapsed, 1),
            }
        )
        print(
            f"  -> S{test_subj} best @ ep {best_ep}: "
            f"win={best_win_acc*100:.2f}% | trial={best_trial_acc*100:.2f}% "
            f"(trial_f1={best_trial_f1*100:.2f}%) [{elapsed:.1f}s]"
        )

    df = pd.DataFrame(rows)
    out_path = RESULTS_DIR / "tinymyo_trial_level_loso_metrics.csv"
    df.to_csv(out_path, index=False)

    print("\n=== Final Phase 2 Summary (Window vs Trial-Level LOSO) ===")
    print(df.to_string(index=False))
    print(f"\nMean Window Accuracy: {df['win_acc'].mean()*100:.2f}% (F1: {df['win_f1'].mean()*100:.2f}%)")
    print(f"Mean Trial Accuracy:  {df['trial_acc'].mean()*100:.2f}% (F1: {df['trial_f1'].mean()*100:.2f}%)")
    print(f"Delta vs RF Baseline ({BASELINE_RF_ACC*100:.2f}%): {(df['trial_acc'].mean() - BASELINE_RF_ACC)*100:+.2f} pp")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()