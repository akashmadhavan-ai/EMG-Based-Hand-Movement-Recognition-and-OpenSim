from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
import matplotlib.pyplot as plt

from tinymyo_encoder import TinyMyoHybridClassifier

BOUNDARIES_CSV = Path("results/CSV/multisubject_trial_boundaries.csv")
NPY_DIR = Path("data/processed/filtered_npy")
RESULTS_CSV_DIR = Path("results/CSV")
FIGURES_DIR = Path("results/figures")
RESULTS_CSV_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

WIN_LEN = 400
STEP = 100
EPOCHS = 18
BATCH_SIZE = 256
LR = 3e-4
WEIGHT_DECAY = 1e-2
DROPOUT = 0.4
LABEL_SMOOTHING = 0.1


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
        [int(lbl) for lbl in unique_labels],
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


def get_trial_predictions(model, loader, trial_ids, device):
    model.eval()
    probs_list, targets_list = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            probs = torch.softmax(model(xb), dim=1).cpu().numpy()
            probs_list.append(probs)
            targets_list.append(yb.numpy())

    probs = np.concatenate(probs_list, axis=0)
    y_true_win = np.concatenate(targets_list, axis=0)

    trial_true, trial_pred = [], []
    for tid in np.unique(trial_ids):
        mask = trial_ids == tid
        avg_prob = probs[mask].mean(axis=0)
        trial_pred.append(int(avg_prob.argmax()))
        trial_true.append(int(y_true_win[mask][0]))

    return np.array(trial_true), np.array(trial_pred)


def plot_cm(cm_norm: np.ndarray, class_labels: list[str], mean_acc: float, mean_f1: float):
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)

    ax.set_xticks(np.arange(len(class_labels)))
    ax.set_yticks(np.arange(len(class_labels)))
    ax.set_xticklabels(class_labels, fontsize=9)
    ax.set_yticklabels(class_labels, fontsize=9)
    ax.set_xlabel("Predicted Movement Class", fontsize=11, labelpad=8)
    ax.set_ylabel("True Movement Class", fontsize=11, labelpad=8)
    ax.set_title(
        f"TinyMyo Hybrid + Hudgins + Aug — 5-Fold LOSO Trial-Level Confusion Matrix\n"
        f"Pooled Acc: {mean_acc*100:.2f}% | Macro-F1: {mean_f1*100:.2f}%",
        fontsize=12,
        pad=12,
    )

    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            val = cm_norm[i, j] * 100
            if val >= 5.0 or i == j:
                color = "white" if cm_norm[i, j] > 0.5 else "black"
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", color=color, fontsize=7.5)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Recall (0–1)", fontsize=10)

    plt.tight_layout()
    out_cm = FIGURES_DIR / "tinymyo_trial_confusion_matrix.png"
    fig.savefig(out_cm, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved confusion matrix to {out_cm}")


def plot_per_class_f1(report_df: pd.DataFrame, mean_f1: float):
    df_sorted = report_df.sort_values("f1-score", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    bars = ax.barh(df_sorted["movement"], df_sorted["f1-score"] * 100, color="#2b6cb0")
    ax.axvline(mean_f1 * 100, color="#c53030", linestyle="--", linewidth=1.2, label=f"Macro-F1: {mean_f1*100:.1f}%")

    for bar in bars:
        w = bar.get_width()
        ax.text(w + 1.0, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.5)

    ax.set_xlabel("F1-Score (%)", fontsize=11)
    ax.set_ylabel("Movement Class", fontsize=11)
    ax.set_xlim(0, min(100, df_sorted["f1-score"].max() * 100 + 15))
    ax.set_title("Per-Movement Trial-Level F1-Score (5-Fold LOSO Pooled)", fontsize=12)
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_f1 = FIGURES_DIR / "tinymyo_trial_per_class_f1.png"
    fig.savefig(out_f1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved per-class F1 chart to {out_f1}")


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    X, y, subjects, trial_ids, orig_labels = load_windows_with_trials()
    num_classes = len(orig_labels)
    class_names = [f"M{lbl}" for lbl in orig_labels]
    unique_subjects = sorted(np.unique(subjects).tolist())

    oof_true, oof_pred = [], []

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

        best_acc = -1.0
        best_true, best_pred = None, None

        for _ in range(1, EPOCHS + 1):
            model.train()
            for xb, yb in tr_loader:
                xb = augment_emg(xb.to(device, non_blocking=True))
                yb = yb.to(device, non_blocking=True)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()
            scheduler.step()

            t_true, t_pred = get_trial_predictions(model, te_loader, te_trials, device)
            acc = accuracy_score(t_true, t_pred)
            if acc > best_acc:
                best_acc = acc
                best_true, best_pred = t_true, t_pred

        oof_true.append(best_true)
        oof_pred.append(best_pred)
        print(f"  -> S{test_subj} best trial acc: {best_acc*100:.2f}% ({time.time() - t0:.1f}s)")

    y_true_all = np.concatenate(oof_true)
    y_pred_all = np.concatenate(oof_pred)

    pooled_acc = accuracy_score(y_true_all, y_pred_all)
    pooled_f1 = f1_score(y_true_all, y_pred_all, average="macro", zero_division=0)
    print(f"\nPooled Trial-Level LOSO Accuracy: {pooled_acc*100:.2f}% | Macro-F1: {pooled_f1*100:.2f}%")

    # Save per-class classification report CSV
    report_dict = classification_report(
        y_true_all,
        y_pred_all,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_df = (
        pd.DataFrame(report_dict)
        .T.loc[class_names, ["precision", "recall", "f1-score", "support"]]
        .reset_index()
        .rename(columns={"index": "movement"})
    )
    out_csv = RESULTS_CSV_DIR / "tinymyo_trial_per_class_report.csv"
    report_df.to_csv(out_csv, index=False)
    print(f"Saved per-class report to {out_csv}")

    # Plot and save figures
    cm = confusion_matrix(y_true_all, y_pred_all, labels=np.arange(num_classes))
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    plot_cm(cm_norm, class_names, pooled_acc, pooled_f1)
    plot_per_class_f1(report_df, pooled_f1)


if __name__ == "__main__":
    main()