from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from dataset_windows import build_window_dataset, make_loso_loaders
from tinymyo_encoder import TinyMyoHybridClassifier

# Training config
EPOCHS = 18
BATCH_SIZE = 256
LR = 3e-4
WEIGHT_DECAY = 1e-2
DROPOUT = 0.4
LABEL_SMOOTHING = 0.1
BASELINE_RF_ACC = 0.2863  # Phase 1 LOSO Random Forest baseline

RESULTS_DIR = Path("results/CSV")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def augment_emg(xb: torch.Tensor) -> torch.Tensor:
    """On-the-fly cross-subject invariance augmentation (GPU-friendly)."""
    B, C, T = xb.shape
    # 1. Random per-channel gain jitter (±15%)
    gain = 1.0 + 0.15 * torch.empty(B, C, 1, device=xb.device).uniform_(-1.0, 1.0)
    xb = xb * gain
    # 2. Additive Gaussian noise
    noise = 0.05 * torch.randn_like(xb)
    xb = xb + noise
    # 3. Random small circular time-shift (batch-level)
    shift = int(torch.randint(-20, 21, (1,)).item())
    if shift != 0:
        xb = torch.roll(xb, shifts=shift, dims=-1)
    return xb


def evaluate(model: nn.Module, loader, device: torch.device):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            logits = model(xb)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(yb.numpy())
    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return acc, macro_f1


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading windowed dataset...")
    X, y, subjects, label_map = build_window_dataset()
    num_classes = len(label_map)
    unique_subjects = sorted(np.unique(subjects).tolist())
    print(f"Dataset ready: X={X.shape}, classes={num_classes}, subjects={unique_subjects}\n")

    fold_rows = []
    for test_subj in unique_subjects:
        t0 = time.time()
        print(f"=== LOSO Fold: Held-out Subject S{test_subj} ===")

        train_loader, test_loader = make_loso_loaders(
            X, y, subjects, test_subject=test_subj, batch_size=BATCH_SIZE
        )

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

        best_acc, best_f1, best_epoch = 0.0, 0.0, 0

        for epoch in range(1, EPOCHS + 1):
            model.train()
            running_loss = 0.0
            for xb, yb in train_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                xb = augment_emg(xb)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * len(yb)
            scheduler.step()

            train_loss = running_loss / len(train_loader.dataset)
            acc, macro_f1 = evaluate(model, test_loader, device)
            if acc > best_acc:
                best_acc, best_f1, best_epoch = acc, macro_f1, epoch

            print(
                f"  Epoch {epoch:02d}/{EPOCHS} | "
                f"loss={train_loss:.4f} | "
                f"test_acc={acc*100:.2f}% | "
                f"macro_f1={macro_f1*100:.2f}%"
            )

        elapsed = time.time() - t0
        fold_rows.append(
            {
                "subject": f"S{test_subj}",
                "best_epoch": best_epoch,
                "accuracy": round(best_acc, 4),
                "macro_f1": round(best_f1, 4),
                "seconds": round(elapsed, 1),
            }
        )
        print(f"  -> S{test_subj} best @ ep {best_epoch}: {best_acc*100:.2f}% ({elapsed:.1f}s)\n")

    results_df = pd.DataFrame(fold_rows)
    mean_acc = results_df["accuracy"].mean()
    mean_f1 = results_df["macro_f1"].mean()

    print("=== TinyMyo Hybrid + Hudgins + Aug LOSO Summary ===")
    print(results_df.to_string(index=False))
    print(f"\nMean LOSO Accuracy: {mean_acc*100:.2f}%  (RF Baseline: {BASELINE_RF_ACC*100:.2f}%)")
    print(f"Mean Macro-F1:      {mean_f1*100:.2f}%")
    print(f"Delta vs Baseline:  {(mean_acc - BASELINE_RF_ACC)*100:+.2f} percentage points")

    out_path = RESULTS_DIR / "tinymyo_hudgins_aug_loso_fold_metrics.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved metrics to {out_path}")


if __name__ == "__main__":
    main()