from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- Paths ---
ROOT = Path(__file__).resolve().parents[2]
M9_DIR = ROOT / "results" / "m9_cnn_transformer"
M9_RAW = M9_DIR / "m9_cnn_transformer_raw.csv"
M9_SUM = M9_DIR / "m9_cnn_transformer_summary.csv"
OUT_FIG = M9_DIR / "m7_vs_m9_comparison.png"
OUT_MD = M9_DIR / "m9_comparison_table.md"

# --- Reference Baselines (8 outer test subjects: S1, S6, S11, S16, S21, S26, S31, S36) ---
M6_MEAN, M6_STD = 0.4589, 0.1306   # Zero-shot 1D-CNN
M7_MEAN, M7_STD = 0.8864, 0.0596   # 2-trial calib 1D-CNN

# --- Load M9 Results ---
if not M9_RAW.exists():
    raise FileNotFoundError(f"Could not find {M9_RAW}. Check that both CSVs are in {M9_DIR}")

raw_df = pd.read_csv(M9_RAW)
m9_mean = raw_df["macro_f1"].mean()
m9_std = raw_df["macro_f1"].std(ddof=1)
m9_acc_mean = raw_df["trial_acc"].mean()
m9_acc_std = raw_df["trial_acc"].std(ddof=1)
m9_bacc_mean = raw_df["balanced_acc"].mean()
m9_bacc_std = raw_df["balanced_acc"].std(ddof=1)

# --- Console & Markdown Table ---
delta_vs_m7 = m9_mean - M7_MEAN
delta_vs_m6 = m9_mean - M6_MEAN

md_lines = [
    "### M6 vs M7 vs M9 Benchmark Comparison (8 Outer Test Subjects)",
    "",
    "| Model | Regime | Macro-F1 (Mean ± Std) | Delta vs M7 |",
    "| :--- | :--- | :---: | :---: |",
    f"| **M6: 1D-CNN** | Zero-shot | {M6_MEAN:.4f} ± {M6_STD:.4f} | {M6_MEAN - M7_MEAN:+.4f} |",
    f"| **M7: 1D-CNN** | 2-trial calibration | **{M7_MEAN:.4f} ± {M7_STD:.4f}** | **0.0000** |",
    f"| **M9: Hybrid CNN-Transformer** | 2-trial calibration (window-level) | {m9_mean:.4f} ± {m9_std:.4f} | {delta_vs_m7:+.4f} |",
    "",
    "#### M9 Per-Subject Breakdown",
    "",
    "| Subject | Macro-F1 | Window Acc | Balanced Acc | Elapsed (s) |",
    "| :--- | :---: | :---: | :---: | :---: |",
]
for _, r in raw_df.iterrows():
    md_lines.append(
        f"| {r['subject']} | {r['macro_f1']:.3f} | {r['trial_acc']:.3f} | {r['balanced_acc']:.3f} | {r['elapsed_s']:.1f} |"
    )

md_text = "\n".join(md_lines)
print(md_text)
OUT_MD.write_text(md_text, encoding="utf-8")
print(f"\nSaved Markdown table -> {OUT_MD}")

# --- Plot Comparison ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)

# Left panel: Overall Macro-F1 comparison
labels = ["M6: 1D-CNN\n(Zero-shot)", "M9: CNN-Transformer\n(2-trial Calib)", "M7: 1D-CNN\n(2-trial Calib)"]
means = [M6_MEAN, m9_mean, M7_MEAN]
stds = [M6_STD, m9_std, M7_STD]
colors = ["#6c757d", "#e07a5f", "#2a9d8f"]

bars = ax1.bar(labels, means, yerr=stds, capsize=6, color=colors, edgecolor="black", linewidth=0.8)
ax1.set_ylim(0, 1.05)
ax1.set_ylabel("Macro-F1 Score")
ax1.set_title("Cross-Subject Macro-F1 (8 Test Subjects)")
ax1.grid(axis="y", linestyle="--", alpha=0.4)
for bar, m, s in zip(bars, means, stds):
    ax1.text(bar.get_x() + bar.get_width() / 2, m + s + 0.025, f"{m:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=9)

# Right panel: M9 per-subject Macro-F1 vs M7 mean
subjects = raw_df["subject"].astype(str).tolist()
f1_vals = raw_df["macro_f1"].values
ax2.bar(subjects, f1_vals, color="#e07a5f", edgecolor="black", linewidth=0.7, label="M9 (per subject)")
ax2.axhline(M7_MEAN, color="#2a9d8f", linestyle="--", linewidth=1.8, label=f"M7 Mean ({M7_MEAN:.4f})")
ax2.axhline(m9_mean, color="#9e2a2b", linestyle=":", linewidth=1.6, label=f"M9 Mean ({m9_mean:.4f})")
ax2.set_ylim(0, 1.05)
ax2.set_ylabel("Macro-F1 Score")
ax2.set_title("M9 Per-Subject Macro-F1 vs M7 Baseline")
ax2.grid(axis="y", linestyle="--", alpha=0.4)
ax2.legend(fontsize=8, loc="lower right")

plt.tight_layout()
plt.savefig(OUT_FIG, bbox_inches="tight")
print(f"Saved comparison figure -> {OUT_FIG}")
plt.show()