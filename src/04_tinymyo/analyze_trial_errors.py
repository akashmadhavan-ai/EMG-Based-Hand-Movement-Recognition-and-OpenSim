from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

# =============================================================================
# Config
# =============================================================================
PRED_CSV = Path("results/CSV/tinymyo_trial_predictions_audited.csv")
OUT_PLOT = Path("results/plots/confusion_matrix_audited.png")
OUT_PAIRS_CSV = Path("results/CSV/top_confused_pairs.csv")
OUT_PLOT.parent.mkdir(parents=True, exist_ok=True)
OUT_PAIRS_CSV.parent.mkdir(parents=True, exist_ok=True)

LABELS = [f"M{i}" for i in range(1, 18)]
OPENSIM_CLASSES = ["M13", "M14", "M17"]
HARD_CLASSES = ["M3", "M4", "M5", "M8"]


def main():
    df = pd.read_csv(PRED_CSV)
    print(f"Loaded {len(df)} trials across subjects: {sorted(df['test_subject'].unique())}")

    y_true = df["y_true"].astype(str).values
    y_pred = df["y_pred"].astype(str).values

    # 1. Raw & row-normalized confusion matrices
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    # 2. Plot heatmap
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Recall", fontsize=11)

    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS, rotation=45, ha="right")
    ax.set_yticklabels(LABELS)
    ax.set_xlabel("Predicted Movement", fontsize=12)
    ax.set_ylabel("True Movement", fontsize=12)
    ax.set_title(
        f"MyoAudit Phase 2 — TinyMyo Nested LOSO Confusion Matrix (n={len(df)} trials)",
        fontsize=13,
        pad=12,
    )

    # Annotate non-zero counts inside cells
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            val = cm[i, j]
            if val > 0:
                color = "white" if cm_norm[i, j] > 0.5 else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=200)
    plt.close()
    print(f"Saved confusion matrix plot -> {OUT_PLOT}\n")

    # 3. Extract top 10 confused pairs (off-diagonal)
    mistakes = df[df["y_true"] != df["y_pred"]]
    pair_counts = (
        mistakes.groupby(["y_true", "y_pred"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    pair_counts["pct_of_true_class"] = (pair_counts["count"] / 30.0 * 100.0).round(1)
    pair_counts.to_csv(OUT_PAIRS_CSV, index=False)

    print("=== Top 10 Confused Pairs (y_true -> y_pred) ===")
    print(pair_counts.head(10).to_string(index=False))

    # 4. Focused breakdown for OpenSim Arm26 classes & hard classes
    print("\n=== OpenSim Arm26 Classes (M13, M14, M17) Top Errors ===")
    for m in OPENSIM_CLASSES:
        sub = pair_counts[pair_counts["y_true"] == m].head(3)
        top_str = ", ".join(f"{r.y_pred} ({r.count})" for r in sub.itertuples()) or "None"
        correct = int(((df["y_true"] == m) & (df["y_pred"] == m)).sum())
        total = int((df["y_true"] == m).sum())
        print(f"  {m}: {correct}/{total} correct ({correct/total:.1%}) | misclassified as -> {top_str}")

    print("\n=== Hard Classes (M3, M4, M5, M8) Top Errors ===")
    for m in HARD_CLASSES:
        sub = pair_counts[pair_counts["y_true"] == m].head(3)
        top_str = ", ".join(f"{r.y_pred} ({r.count})" for r in sub.itertuples()) or "None"
        correct = int(((df["y_true"] == m) & (df["y_pred"] == m)).sum())
        total = int((df["y_true"] == m).sum())
        print(f"  {m}: {correct}/{total} correct ({correct/total:.1%}) | misclassified as -> {top_str}")

    # 5. Per-class classification report
    print("\n=== Per-Class Classification Report ===")
    print(classification_report(y_true, y_pred, labels=LABELS, zero_division=0))


if __name__ == "__main__":
    main()