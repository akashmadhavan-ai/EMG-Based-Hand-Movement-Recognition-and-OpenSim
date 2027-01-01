from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

EXPECTED_SUBJECTS = ["S1", "S6", "S11", "S16", "S21", "S26", "S31", "S36"]

COMPARISONS = [
    ("M7 vs M6 (trial F1)", "M6_zero_shot_trial_f1", "M7_2rep_34trial_trial_f1"),
    ("M7 vs M6 (window F1)", "M6_zero_shot_win_f1", "M7_2rep_34trial_win_f1"),
    ("M7 vs M9 (window F1)", "M9_2rep_34trial_win_f1", "M7_2rep_34trial_win_f1"),
]


def rank_biserial_paired(diffs: np.ndarray) -> float:
    nz = diffs[diffs != 0]
    if len(nz) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nz))
    w_plus = float(np.sum(ranks[nz > 0]))
    w_minus = float(np.sum(ranks[nz < 0]))
    return (w_plus - w_minus) / (w_plus + w_minus)


def evaluate_pair(df: pd.DataFrame, label: str, col_a: str, col_b: str) -> dict:
    a = df[col_a].to_numpy(dtype=np.float64)
    b = df[col_b].to_numpy(dtype=np.float64)
    diffs = b - a
    n = len(diffs)

    wilcoxon_res = stats.wilcoxon(
        b, a, zero_method="wilcox", alternative="two-sided", method="exact"
    )
    r_rb = rank_biserial_paired(diffs)

    mean_diff = float(np.mean(diffs))
    sd_diff = float(np.std(diffs, ddof=1))
    se_diff = sd_diff / np.sqrt(n)
    t_res = stats.ttest_rel(b, a)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_low = mean_diff - t_crit * se_diff
    ci_high = mean_diff + t_crit * se_diff
    cohens_dz = mean_diff / sd_diff if sd_diff > 0 else float("inf")
    shapiro_w, shapiro_p = stats.shapiro(diffs)

    return {
        "label": label,
        "col_baseline": col_a,
        "col_candidate": col_b,
        "n_subjects": n,
        "baseline_mean": round(float(np.mean(a)), 4),
        "baseline_sd": round(float(np.std(a, ddof=1)), 4),
        "candidate_mean": round(float(np.mean(b)), 4),
        "candidate_sd": round(float(np.std(b, ddof=1)), 4),
        "mean_diff": round(mean_diff, 4),
        "sd_diff": round(sd_diff, 4),
        "ci_95_low": round(float(ci_low), 4),
        "ci_95_high": round(float(ci_high), 4),
        "improved_subjects": int(np.sum(diffs > 0)),
        "wilcoxon_exact": {
            "statistic": float(wilcoxon_res.statistic),
            "p_value": float(wilcoxon_res.pvalue),
            "method": "exact",
            "rank_biserial_r": round(float(r_rb), 4),
        },
        "paired_t_test": {
            "t_statistic": round(float(t_res.statistic), 4),
            "df": n - 1,
            "p_value": float(t_res.pvalue),
            "cohens_dz": round(float(cohens_dz), 4),
        },
        "shapiro_wilk_diffs": {
            "W": round(float(shapiro_w), 4),
            "p_value": round(float(shapiro_p), 4),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description="Run exact paired M8 statistical tests from results/m8_paired_subject_scores.csv."
    )
    p.add_argument("--csv", type=Path, default=Path("results/m8_paired_subject_scores.csv"))
    p.add_argument("--out-json", type=Path, default=Path("results/phase4/m8_exact_paired_stats.json"))
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    df["subject"] = df["subject"].astype(str).str.strip().str.upper()

    missing = [s for s in EXPECTED_SUBJECTS if s not in set(df["subject"])]
    if missing:
        raise ValueError(f"Missing expected outer subjects in {args.csv}: {missing}")

    df = df.set_index("subject").loc[EXPECTED_SUBJECTS].reset_index()

    results = []
    print("\n=== M8 Exact Paired Statistical Evaluation (N = 8 Outer Subjects) ===")
    for label, col_a, col_b in COMPARISONS:
        res = evaluate_pair(df, label, col_a, col_b)
        results.append(res)
        print(f"\n--- {label} ---")
        print(f"Baseline  ({col_a}): {res['baseline_mean']:.4f} ± {res['baseline_sd']:.4f}")
        print(f"Candidate ({col_b}): {res['candidate_mean']:.4f} ± {res['candidate_sd']:.4f}")
        print(
            f"Diff (B-A): {res['mean_diff']:+.4f} ± {res['sd_diff']:.4f} "
            f"(95% CI: [{res['ci_95_low']:+.4f}, {res['ci_95_high']:+.4f}]) | "
            f"Improved: {res['improved_subjects']}/{res['n_subjects']}"
        )
        print(
            f"Exact Wilcoxon : W = {res['wilcoxon_exact']['statistic']:.1f}, "
            f"p = {res['wilcoxon_exact']['p_value']:.6f}, "
            f"r_rb = {res['wilcoxon_exact']['rank_biserial_r']:+.4f}"
        )
        print(
            f"Paired t-test  : t({res['paired_t_test']['df']}) = {res['paired_t_test']['t_statistic']:.4f}, "
            f"p = {res['paired_t_test']['p_value']:.6f}, "
            f"Cohen's dz = {res['paired_t_test']['cohens_dz']:+.4f}"
        )
        print(
            f"Shapiro-Wilk   : W = {res['shapiro_wilk_diffs']['W']:.4f}, "
            f"p = {res['shapiro_wilk_diffs']['p_value']:.4f}"
        )

    payload = {
        "source_csv": str(args.csv),
        "subjects": EXPECTED_SUBJECTS,
        "comparisons": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved -> {args.out_json}\n")


if __name__ == "__main__":
    main()
