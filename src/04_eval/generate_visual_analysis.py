import pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT_DIR = pathlib.Path("results/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "axes.facecolor": "#1e293b",
    "axes.edgecolor": "#475569",
    "axes.labelcolor": "#e2e8f0",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1",
    "text.color": "#f8fafc",
    "grid.color": "#334155",
    "grid.alpha": 0.55,
    "font.size": 10,
})

# ---------------------------------------------------------
# FIG 1: LOSO Benchmark (k_reps = 0..3) — Baseline vs Neural
# ---------------------------------------------------------
k_reps = np.array([0, 1, 2, 3])
win_base_m, win_base_s = np.array([0.1892, 0.5112, 0.5942, 0.6457]), np.array([0.0712, 0.0692, 0.0672, 0.0642])
win_nn_m,   win_nn_s   = np.array([0.2468, 0.5131, 0.5949, 0.6570]), np.array([0.0587, 0.0504, 0.0621, 0.0710])

tri_base_m, tri_base_s = np.array([0.2401, 0.7693, 0.8501, 0.8991]), np.array([0.1144, 0.0887, 0.0718, 0.0599])
tri_nn_m,   tri_nn_s   = np.array([0.3997, 0.7729, 0.8567, 0.9074]), np.array([0.1186, 0.0616, 0.0749, 0.0716])

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
w = 0.36

for ax, bm, bs, nm, ns, title in [
    (axes[0], win_base_m, win_base_s, win_nn_m, win_nn_s, "Window Macro-F1 (k = 0..3)"),
    (axes[1], tri_base_m, tri_base_s, tri_nn_m, tri_nn_s, "Trial Macro-F1 (k = 0..3)"),
]:
    b1 = ax.bar(k_reps - w/2, bm, w, yerr=bs, capsize=4, color="#64748b", label="Hudgins + LogReg (40 subj)", error_kw={"ecolor": "#cbd5e1", "lw": 1.2})
    b2 = ax.bar(k_reps + w/2, nm, w, yerr=ns, capsize=4, color="#38bdf8", label="Neural Part 3 (S21–S40)", error_kw={"ecolor": "#e0f2fe", "lw": 1.2})
    ax.set_xticks(k_reps)
    ax.set_xticklabels([f"k = {k}" for k in k_reps])
    ax.set_ylim(0, 1.08)
    ax.set_title(title, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for rect, val in zip(b2, nm):
        ax.text(rect.get_x() + rect.get_width()/2, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, color="#e0f2fe", fontweight="bold")

# Annotate the zero-shot jump on Trial Macro-F1
axes[1].annotate(
    "+0.1596 zero-shot gain",
    xy=(0 + w/2, tri_nn_m[0]), xytext=(0.45, 0.56),
    arrowprops=dict(arrowstyle="->", color="#facc15", lw=1.4),
    fontsize=9, fontweight="bold", color="#facc15",
)

axes[0].set_ylabel("Macro-F1 Score")
axes[0].legend(loc="lower right", frameon=True, facecolor="#0f172a", edgecolor="#334155")
fig.suptitle("NinaPro DB2 (E1) LOSO Benchmark: Baseline vs. Neural Model", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(OUT_DIR / "fig1_loso_benchmark_k0_to_k3.png", dpi=220, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# FIG 2: 40-Subject Confidence Shift (T=1.00 -> T=0.35)
# ---------------------------------------------------------
conf_csv = pathlib.Path("results/loso40_confidence_summary.csv")
if conf_csv.exists():
    df = pd.read_csv(conf_csv)
    # Detect column names flexibly
    subj_col = next((c for c in df.columns if "subj" in c.lower()), df.columns[0])
    soft_col = next((c for c in df.columns if "soft" in c.lower() or "1.0" in c.lower() or "t1" in c.lower()), df.columns[1])
    sharp_col = next((c for c in df.columns if "sharp" in c.lower() or "0.35" in c.lower() or "t035" in c.lower()), df.columns[2])

    df = df.sort_values(soft_col, ascending=True).reset_index(drop=True)
    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(10.5, 9.5))
    ax.hlines(y, df[soft_col], df[sharp_col], color="#475569", linewidth=1.8, zorder=1)
    ax.scatter(df[soft_col], y, color="#94a3b8", s=42, label=f"Soft (T=1.00)  mean={df[soft_col].mean():.4f}", zorder=3)
    ax.scatter(df[sharp_col], y, color="#22d3ee", s=42, label=f"Sharp (T=0.35) mean={df[sharp_col].mean():.4f}", zorder=3)

    ax.axvline(df[soft_col].mean(), color="#94a3b8", linestyle=":", lw=1.1, alpha=0.8)
    ax.axvline(df[sharp_col].mean(), color="#22d3ee", linestyle=":", lw=1.1, alpha=0.8)

    ax.set_yticks(y)
    ax.set_yticklabels(df[subj_col].astype(str), fontsize=8)
    ax.set_xlim(0.1, 1.02)
    ax.set_xlabel("Mean Top-1 Prediction Confidence")
    ax.set_title("40-Subject Confidence Shift Under Temperature Scaling (T = 1.00 → 0.35)", fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="#0f172a", edgecolor="#334155")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig2_40subj_confidence_shift.png", dpi=220, bbox_inches="tight")
    plt.close()
    print("[OK] Saved fig2_40subj_confidence_shift.png")
else:
    print(f"[SKIP] {conf_csv} not found.")

# ---------------------------------------------------------
# FIG 3: S1_trial_1 Joint RMSE Heatmap (Soft vs Sharp vs Hard)
# ---------------------------------------------------------
joints = ["MEAN\nRMSE", "flexion", "deviation", "pro_sup", "thumb\nabd", "thumb\nflex", "MCP2\nflex", "PIP\nflex", "DIP\nflex"]
data = np.array([
    [9.48,  0.69,  3.36, 0.00, 5.96, 12.27, 19.59, 19.93, 13.99],  # Soft T=1.00
    [9.87,  0.67,  9.53, 0.00, 7.11, 12.60, 18.29, 18.00, 12.76],  # Sharp T=0.35
    [12.82, 1.05, 14.80, 0.00, 9.93, 17.54, 22.81, 21.60, 14.83],  # Hard top-1
])
rows = ["Soft (T = 1.00)", "Sharp (T = 0.35)", "Hard (top-1)"]

fig, ax = plt.subplots(figsize=(11.5, 3.4))
im = ax.imshow(data, cmap="magma_r", aspect="auto", vmin=0, vmax=24)

ax.set_xticks(np.arange(len(joints)))
ax.set_xticklabels(joints, fontsize=9.5, fontweight="bold")
ax.set_yticks(np.arange(len(rows)))
ax.set_yticklabels(rows, fontsize=10, fontweight="bold")

for i in range(data.shape[0]):
    for j in range(data.shape[1]):
        val = data[i, j]
        txt_color = "#0f172a" if val < 11 else "#f8fafc"
        ax.text(j, i, f"{val:.2f}°", ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold")

cbar = plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
cbar.set_label("RMSE (degrees)", color="#e2e8f0")
cbar.ax.yaxis.set_tick_params(color="#cbd5e1")
plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#cbd5e1")

ax.set_title("OpenSim Kinematic RMSE by Joint & Mapping Strategy (S1_trial_1, wrist.osim)", fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig(OUT_DIR / "fig3_rmse_heatmap_soft_sharp_hard.png", dpi=220, bbox_inches="tight")
plt.close()

print("[OK] Saved fig1_loso_benchmark_k0_to_k3.png")
print("[OK] Saved fig3_rmse_heatmap_soft_sharp_hard.png")
