from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

# Repository-relative output path (no hard-coded Windows drive letters)
REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_MD = REPO_ROOT / "results" / "m8_statistical_validation.md"
OUT_CSV = REPO_ROOT / "results" / "m8_paired_subject_scores.csv"

SUBJECTS = ["S1", "S6", "S11", "S16", "S21", "S26", "S31", "S36"]

# Leak-free per-subject Macro-F1 scores from the audited M6/M7 Kaggle run
M6_TRIAL_F1 = np.array([0.3180, 0.4038, 0.2986, 0.0574, 0.5149, 0.3916, 0.1620, 0.4610])
M6_WIN_F1   = np.array([0.3044, 0.2435, 0.1944, 0.0562, 0.3113, 0.1931, 0.1605, 0.3157])

M7_TRIAL_F1 = np.array([0.9537, 0.9337, 0.8545, 0.8934, 0.7511, 0.8964, 0.8734, 0.8669])
M7_WIN_F1   = np.array([0.7895, 0.7054, 0.5547, 0.6627, 0.5148, 0.6462, 0.5799, 0.6768])

# M9 window-level Macro-F1 scores (2-repetition / 34-trial calibration)
M9_WIN_F1   = np.array([0.7390, 0.7040, 0.5760, 0.6310, 0.5390, 0.5780, 0.5420, 0.6280])


def bootstrap_ci(data, n_boot=10000, ci=0.95, seed=42):
    rng = np.random.default_rng(seed)
    means = [rng.choice(data, size=len(data), replace=True).mean() for _ in range(n_boot)]
    alpha = (1 - ci) / 2
    return float(np.percentile(means, 100 * alpha)), float(np.percentile(means, 100 * (1 - alpha)))


def student_t_ci(data, ci=0.95):
    mean = float(np.mean(data))
    sem = float(stats.sem(data))
    low, high = stats.t.interval(ci, df=len(data) - 1, loc=mean, scale=sem)
    return float(low), float(high)


def cohens_dz(diff):
    return float(np.mean(diff) / (np.std(diff, ddof=1) + 1e-12))


def holm_bonferroni(p_values):
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        prev = max(prev, val)
        adj[idx] = prev
    return adj


def summarize_array(name, arr):
    t_lo, t_hi = student_t_ci(arr)
    b_lo, b_hi = bootstrap_ci(arr)
    return {
        "Model": name,
        "Mean": np.mean(arr),
        "Std": np.std(arr, ddof=1),
        "Median": np.median(arr),
        "t_CI": f"[{t_lo:.4f}, {t_hi:.4f}]",
        "Boot_CI": f"[{b_lo:.4f}, {b_hi:.4f}]",
    }


def main():
    # 1. Save paired per-subject CSV
    paired_df = pd.DataFrame({
        "subject": SUBJECTS,
        "M6_zero_shot_trial_f1": M6_TRIAL_F1,
        "M6_zero_shot_win_f1": M6_WIN_F1,
        "M7_2rep_34trial_trial_f1": M7_TRIAL_F1,
        "M7_2rep_34trial_win_f1": M7_WIN_F1,
        "M9_2rep_34trial_win_f1": M9_WIN_F1,
    })
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    paired_df.to_csv(OUT_CSV, index=False)

    # 2. Descriptive summaries
    summaries = [
        summarize_array("M6: 1D-CNN (Zero-shot, Trial)", M6_TRIAL_F1),
        summarize_array("M6: 1D-CNN (Zero-shot, Window)", M6_WIN_F1),
        summarize_array("M7: 1D-CNN (2-rep / 34-trial, Trial)", M7_TRIAL_F1),
        summarize_array("M7: 1D-CNN (2-rep / 34-trial, Window)", M7_WIN_F1),
        summarize_array("M9: CNN-Transformer (2-rep / 34-trial, Window)", M9_WIN_F1),
    ]

    # 3. Paired hypothesis tests (exact same 8 subjects)
    comparisons = [
        ("M7 vs M6 (Trial-level)",  M7_TRIAL_F1, M6_TRIAL_F1),
        ("M7 vs M6 (Window-level)", M7_WIN_F1,   M6_WIN_F1),
        ("M9 vs M6 (Window-level)", M9_WIN_F1,   M6_WIN_F1),
        ("M7 vs M9 (Window-level)", M7_WIN_F1,   M9_WIN_F1),
    ]

    test_rows = []
    wilcox_ps, t_ps = [], []
    for label, a, b in comparisons:
        diff = a - b
        w_stat, w_p = stats.wilcoxon(a, b, zero_method="wilcox")
        t_stat, t_p = stats.ttest_rel(a, b)
        dz = cohens_dz(diff)
        b_lo, b_hi = bootstrap_ci(diff)
        wilcox_ps.append(float(w_p))
        t_ps.append(float(t_p))
        test_rows.append({
            "Comparison": label,
            "Delta": float(np.mean(diff)),
            "Delta_Boot_CI": f"[{b_lo:.4f}, {b_hi:.4f}]",
            "Wilcoxon_W": float(w_stat),
            "Wilcoxon_p": float(w_p),
            "Paired_t": float(t_stat),
            "Paired_t_p": float(t_p),
            "Cohens_dz": dz,
        })

    adj_wp = holm_bonferroni(wilcox_ps)
    adj_tp = holm_bonferroni(t_ps)
    for i, row in enumerate(test_rows):
        row["Wilcoxon_p_Holm"] = adj_wp[i]
        row["Paired_t_p_Holm"] = adj_tp[i]

    # 4. Write Markdown report
    lines = [
        "# M8 Paired Statistical Validation (Audited, Leak-Free)",
        "",
        "All comparisons use **paired per-subject Macro-F1 scores** across the exact same **8 outer test subjects** (`S1, S6, S11, S16, S21, S26, S31, S36`), with Holm-Bonferroni correction across the 4 tests ($\\alpha = 0.05$).",
        "",
        "## 1. Descriptive Statistics & Confidence Intervals",
        "",
        "| Model & Granularity | Mean ± Std | Median | Student-$t$ 95% CI | Bootstrap 95% CI |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        lines.append(
            f"| {s['Model']} | {s['Mean']:.4f} ± {s['Std']:.4f} | {s['Median']:.4f} | {s['t_CI']} | {s['Boot_CI']} |"
        )

    lines += [
        "",
        "## 2. Paired Hypothesis Tests (Holm-Bonferroni Corrected)",
        "",
        "| Comparison | Mean Δ | Δ Bootstrap 95% CI | Wilcoxon $W$ | Wilcoxon $p$ (Holm) | Paired $t$-test $p$ (Holm) | Cohen's $d_z$ | Significant? |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in test_rows:
        sig = "Yes" if r["Wilcoxon_p_Holm"] < 0.05 else "No"
        lines.append(
            f"| **{r['Comparison']}** | {r['Delta']:+.4f} | {r['Delta_Boot_CI']} | {r['Wilcoxon_W']:.1f} | {r['Wilcoxon_p']:.4f} ({r['Wilcoxon_p_Holm']:.4f}) | {r['Paired_t_p']:.2e} ({r['Paired_t_p_Holm']:.2e}) | {r['Cohens_dz']:.2f} | {sig} |"
        )

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved Markdown: {OUT_MD}")
    print(f"Saved CSV:      {OUT_CSV}")


if __name__ == "__main__":
    main()