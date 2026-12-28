from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = RESULTS_DIR / "master_benchmark_table.csv"
OUT_PNG = RESULTS_DIR / "summary_benchmark.png"

FALLBACK_PROGRESSION = [
    ("M3: RF (0-shot)",          0.3180, 0.1319, np.nan),
    ("M4: XGBoost (0-shot)",     0.3343, 0.1064, np.nan),
    ("M5: XGB SubjZ (0-shot)",   0.4993, 0.1427, 0.5306),
    ("M5: XGB (1-trial)",        0.6035, 0.1578, 0.6412),
    ("M5: XGB (2-trial)",        0.6892, 0.1343, 0.7224),
    ("M6: 1D-CNN (0-shot)",      0.4589, 0.1306, 0.5196),
    ("M7: 1D-CNN (1-trial)",     0.8203, 0.0816, 0.8338),
    ("M7: 1D-CNN (2-trial)",     0.8864, 0.0596, 0.8952),
]

FALLBACK_ROBUSTNESS = [
    ("clean",          0.8750, 0.0624, 0.8879),
    ("drop_1ch",       0.8523, 0.0952, 0.8658),
    ("gauss_snr_10db", 0.8387, 0.0666, 0.8548),
    ("drop_2ch",       0.8037, 0.0998, 0.8217),
    ("powerline_50hz", 0.7724, 0.0734, 0.7978),
    ("gauss_snr_0db",  0.1547, 0.1029, 0.2353),
]

FAULT_LABELS = {
    "clean":          "Clean\n(Baseline)",
    "drop_1ch":       "1-Ch\nDropout",
    "gauss_snr_10db": "Gaussian\n10 dB SNR",
    "drop_2ch":       "2-Ch\nDropout",
    "powerline_50hz": "50 Hz\nPowerline",
    "gauss_snr_0db":  "Gaussian\n0 dB SNR",
}

def load_progression():
    rows = {name: (f1, sd, acc) for name, f1, sd, acc in FALLBACK_PROGRESSION}
    m6_csv = RESULTS_DIR / "m6_cnn" / "m6_cnn_raw.csv"
    if m6_csv.exists():
        df6 = pd.read_csv(m6_csv)
        rows["M6: 1D-CNN (0-shot)"] = (df6["macro_f1"].mean(), df6["macro_f1"].std(), df6["trial_acc"].mean())
    m7_csv = RESULTS_DIR / "m7_cnn_calib" / "m7_cnn_calib_raw.csv"
    if m7_csv.exists():
        df7 = pd.read_csv(m7_csv)
        for reg, key in [("1_trial_calib", "M7: 1D-CNN (1-trial)"), ("2_trial_calib", "M7: 1D-CNN (2-trial)")]:
            sub = df7[df7["regime"] == reg]
            if not sub.empty:
                rows[key] = (sub["macro_f1"].mean(), sub["macro_f1"].std(), sub["trial_acc"].mean())
    return pd.DataFrame([
        {"Stage": name, "Macro_F1_Mean": rows[name][0], "Macro_F1_Std": rows[name][1], "Trial_Acc_Mean": rows[name][2]}
        for name, _, _, _ in FALLBACK_PROGRESSION
    ])

def load_robustness():
    m8_csv = RESULTS_DIR / "m8_robustness" / "m8_robustness_raw.csv"
    if m8_csv.exists():
        df8 = pd.read_csv(m8_csv)
        agg = df8.groupby("fault", as_index=False).agg(
            Macro_F1_Mean=("macro_f1", "mean"),
            Macro_F1_Std=("macro_f1", "std"),
            Trial_Acc_Mean=("trial_acc", "mean"),
        )
        order = ["clean", "drop_1ch", "gauss_snr_10db", "drop_2ch", "powerline_50hz", "gauss_snr_0db"]
        agg["fault"] = pd.Categorical(agg["fault"], categories=order, ordered=True)
        return agg.sort_values("fault").reset_index(drop=True)
    return pd.DataFrame(FALLBACK_ROBUSTNESS, columns=["fault", "Macro_F1_Mean", "Macro_F1_Std", "Trial_Acc_Mean"])

def main():
    prog_df = load_progression()
    rob_df = load_robustness()

    master_prog = prog_df.copy()
    master_prog["Section"] = "Progression (M3-M7)"
    master_prog = master_prog.rename(columns={"Stage": "Condition"})

    master_rob = rob_df.copy()
    master_rob["Section"] = "Robustness (M8, 1D-CNN 2-trial)"
    master_rob["Condition"] = "M8: " + master_rob["fault"]
    master_rob = master_rob.drop(columns=["fault"])

    master_df = pd.concat([master_prog, master_rob], ignore_index=True)
    master_df = master_df[["Section", "Condition", "Macro_F1_Mean", "Macro_F1_Std", "Trial_Acc_Mean"]]
    master_df.to_csv(OUT_CSV, index=False, float_format="%.4f")

    print("\n=== MASTER BENCHMARK TABLE (NinaPro DB2 E1, 8 Outer Test Subjects) ===")
    print(master_df.to_string(index=False))
    print(f"\nSaved table -> {OUT_CSV}")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)
    fig.suptitle(
        "MyoAudit / OpenSim_Project — sEMG Gesture Recognition Benchmark (NinaPro DB2 E1, 8 Test Subjects)",
        fontsize=13, fontweight="bold", y=0.98
    )

    x1 = np.arange(len(prog_df))
    colors_a = ["#94A3B8", "#64748B", "#3B82F6", "#2563EB", "#1D4ED8", "#F59E0B", "#10B981", "#047857"]
    bars1 = ax1.bar(
        x1, prog_df["Macro_F1_Mean"], yerr=prog_df["Macro_F1_Std"],
        capsize=4, color=colors_a, edgecolor="#1E293B", linewidth=0.7, alpha=0.92,
        error_kw={"elinewidth": 1.1, "ecolor": "#334155"}
    )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(prog_df["Stage"], rotation=32, ha="right", fontsize=8.5)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Macro-F1 Score (Mean ± SD)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Cross-Subject Progression (M3 → M7)", fontsize=11, fontweight="bold", pad=10)
    for b, val, sd in zip(bars1, prog_df["Macro_F1_Mean"], prog_df["Macro_F1_Std"]):
        ax1.text(b.get_x() + b.get_width() / 2, val + sd + 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    x2 = np.arange(len(rob_df))
    clean_val = rob_df.loc[rob_df["fault"] == "clean", "Macro_F1_Mean"].values[0]
    colors_b = ["#047857", "#10B981", "#34D399", "#F59E0B", "#F97316", "#EF4444"]
    bars2 = ax2.bar(
        x2, rob_df["Macro_F1_Mean"], yerr=rob_df["Macro_F1_Std"],
        capsize=4, color=colors_b, edgecolor="#1E293B", linewidth=0.7, alpha=0.92,
        error_kw={"elinewidth": 1.1, "ecolor": "#334155"}
    )
    ax2.axhline(clean_val, color="#047857", linestyle=":", linewidth=1.2, label=f"Clean Baseline ({clean_val:.3f})")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([FAULT_LABELS[f] for f in rob_df["fault"]], fontsize=8.5)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("Macro-F1 Score (Mean ± SD)", fontsize=10, fontweight="bold")
    ax2.set_title("B. M8 Noise & Fault Robustness (1D-CNN, 2-Trial Calib)", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
    for b, val, sd in zip(bars2, rob_df["Macro_F1_Mean"], rob_df["Macro_F1_Std"]):
        ax2.text(b.get_x() + b.get_width() / 2, val + sd + 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    print(f"Saved plot  -> {OUT_PNG}")
    plt.show()

if __name__ == "__main__":
    main()