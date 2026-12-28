from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(r"D:\OpenSim_Project")
RESULTS = ROOT / "results"
M9_RAW = RESULTS / "m9_cnn_transformer" / "m9_cnn_transformer_raw.csv"
OUT_MD = RESULTS / "m8_statistical_validation.md"

# Reference summary stats (8 outer test subjects: S1, S6, S11, S16, S21, S26, S31, S36)
REF_M6 = (0.4589, 0.1306, 8)  # (mean, std, n)
REF_M7 = (0.8864, 0.0596, 8)

def t_ci_95(mean, std, n):
    se = std / np.sqrt(n)
    margin = stats.t.ppf(0.975, df=n - 1) * se
    return mean - margin, mean + margin

def one_sample_wilcoxon(vals, ref_mean):
    diffs = np.asarray(vals) - ref_mean
    stat, p = stats.wilcoxon(diffs, alternative="two-sided")
    return stat, p

# 1. Load M9
if not M9_RAW.exists():
    raise FileNotFoundError(f"Missing {M9_RAW}")

m9_df = pd.read_csv(M9_RAW).sort_values("subject").reset_index(drop=True)
m9_f1 = m9_df["macro_f1"].values
n = len(m9_f1)
m9_mean, m9_std = m9_f1.mean(), m9_f1.std(ddof=1)
m9_lo, m9_hi = t_ci_95(m9_mean, m9_std, n)

m6_lo, m6_hi = t_ci_95(*REF_M6)
m7_lo, m7_hi = t_ci_95(*REF_M7)

# 2. Wilcoxon tests vs M7 and M6 means (non-parametric across 8 outer subjects)
w_vs_m7, p_vs_m7 = one_sample_wilcoxon(m9_f1, REF_M7[0])
w_vs_m6, p_vs_m6 = one_sample_wilcoxon(m9_f1, REF_M6[0])

# Also compute paired t-test equivalents against the fixed benchmark means
t_vs_m7, pt_vs_m7 = stats.ttest_1samp(m9_f1, popmean=REF_M7[0])
t_vs_m6, pt_vs_m6 = stats.ttest_1samp(m9_f1, popmean=REF_M6[0])

# 3. Format Markdown summary
lines = [
    "### M8 Statistical Validation Summary (8 Outer Test Subjects, $\\alpha = 0.05$)",
    "",
    "#### 95% Confidence Intervals (Macro-F1, $n = 8$, Student-$t$)",
    "",
    "| Model | Regime | Mean ± Std | 95% CI |",
    "| :--- | :--- | :---: | :---: |",
    f"| **M6: 1D-CNN** | Zero-shot | {REF_M6[0]:.4f} ± {REF_M6[1]:.4f} | [{m6_lo:.4f}, {m6_hi:.4f}] |",
    f"| **M7: 1D-CNN** | 2-trial calibration | **{REF_M7[0]:.4f} ± {REF_M7[1]:.4f}** | **[{m7_lo:.4f}, {m7_hi:.4f}]** |",
    f"| **M9: Hybrid CNN-Transformer** | 2-trial calib (window-level) | {m9_mean:.4f} ± {m9_std:.4f} | [{m9_lo:.4f}, {m9_hi:.4f}] |",
    "",
    "#### Hypothesis Tests (M9 Per-Subject Scores vs. Benchmark Means)",
    "",
    "| Comparison | Delta (M9 − Ref) | Wilcoxon $W$ | Wilcoxon $p$-value | $t$-test $p$-value | Significant ($p < 0.05$)? |",
    "| :--- | :---: | :---: | :---: | :---: | :---: |",
    f"| **M9 vs M7 (0.8864)** | {m9_mean - REF_M7[0]:+.4f} | {w_vs_m7:.1f} | {p_vs_m7:.4f} | {pt_vs_m7:.4e} | {'Yes' if p_vs_m7 < 0.05 else 'No'} |",
    f"| **M9 vs M6 (0.4589)** | {m9_mean - REF_M6[0]:+.4f} | {w_vs_m6:.1f} | {p_vs_m6:.4f} | {pt_vs_m6:.4e} | {'Yes' if p_vs_m6 < 0.05 else 'No'} |",
    "",
    "*(Note: Per-subject tests compare M9's 8 outer-subject scores against the published M6/M7 8-subject means; replace with exact paired scores if per-subject M6/M7 CSVs are added later.)*",
]

report = "\n".join(lines)
print(report)
OUT_MD.write_text(report, encoding="utf-8")
print(f"\nSaved -> {OUT_MD}")