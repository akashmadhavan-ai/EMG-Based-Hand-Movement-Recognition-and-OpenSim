from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import rankdata, spearmanr


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_DIR / "results"
CSV_DIR = RESULTS_DIR / "CSV"
PNG_DIR = RESULTS_DIR / "PNG"

INPUT_FILE = (
    CSV_DIR / "normalized_emg_subject_movement_summary.csv"
)

RANKING_FILE = (
    CSV_DIR / "movement_subject_rankings.csv"
)

MEAN_RANK_FILE = (
    CSV_DIR / "movement_mean_rankings.csv"
)

SUBJECT_CORRELATION_FILE = (
    CSV_DIR / "movement_subject_spearman_correlations.csv"
)

FEATURE_AGREEMENT_FILE = (
    CSV_DIR / "movement_rms_mav_rank_agreement.csv"
)

SUMMARY_FILE = (
    CSV_DIR / "movement_ranking_consistency_summary.csv"
)

CSV_DIR.mkdir(parents=True, exist_ok=True)
PNG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CONFIGURATION
# ============================================================

SUBJECTS = ["S1", "S2", "S3", "S4", "S5"]

MOVEMENTS = list(range(1, 18))

CHANNELS = list(range(1, 13))

FEATURES = ["RMS", "MAV"]

EXPECTED_INPUT_ROWS = 5 * 17 * 12


# ============================================================
# 3. LOAD DATA
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

print("MOVEMENT RANKING CONSISTENCY ANALYSIS")
print("=" * 60)

print(f"Input records: {len(df)}")


# ============================================================
# 4. VALIDATE INPUT
# ============================================================

required_columns = [
    "subject",
    "movement",
    "channel",
    "RMS",
    "MAV"
]

missing_columns = (
    set(required_columns) - set(df.columns)
)

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if len(df) != EXPECTED_INPUT_ROWS:
    raise ValueError(
        f"Expected {EXPECTED_INPUT_ROWS} rows, "
        f"found {len(df)}"
    )

if df.duplicated(
    ["subject", "movement", "channel"]
).any():
    raise ValueError("Duplicate records detected.")

if df[FEATURES].isna().any().any():
    raise ValueError("Missing feature values detected.")

if not np.isfinite(
    df[FEATURES].to_numpy()
).all():
    raise ValueError("Non-finite feature values detected.")

if (df[FEATURES] < 0).any().any():
    raise ValueError("Negative feature values detected.")

if set(df["subject"].unique()) != set(SUBJECTS):
    raise ValueError("Unexpected subjects.")

if set(df["movement"].unique()) != set(MOVEMENTS):
    raise ValueError("Unexpected movements.")

if set(df["channel"].unique()) != set(CHANNELS):
    raise ValueError("Unexpected channels.")

print("[PASS] Input dataset validated")


# ============================================================
# 5. CALCULATE MOVEMENT RANKINGS
# ============================================================

ranking_records = []

for feature in FEATURES:

    for subject in SUBJECTS:

        for channel in CHANNELS:

            subset = df[
                (df["subject"] == subject)
                & (df["channel"] == channel)
            ].sort_values("movement")

            values = subset[feature].to_numpy()

            # Highest amplitude receives rank 1.
            ranks = rankdata(
                -values,
                method="average"
            )

            for movement, value, rank in zip(
                subset["movement"],
                values,
                ranks
            ):

                ranking_records.append({

                    "feature": feature,

                    "subject": subject,

                    "channel": channel,

                    "movement": movement,

                    "feature_value": value,

                    "movement_rank": rank

                })


rankings = pd.DataFrame(ranking_records)


# ============================================================
# 6. SAVE INDIVIDUAL RANKINGS
# ============================================================

rankings.to_csv(
    RANKING_FILE,
    index=False
)

print(
    f"[PASS] Individual rankings saved: {RANKING_FILE}"
)


# ============================================================
# 7. CALCULATE MEAN RANKINGS
# ============================================================

mean_rankings = (

    rankings.groupby(
        ["feature", "channel", "movement"]
    )["movement_rank"]

    .agg(
        mean_rank="mean",
        std_rank="std",
        minimum_rank="min",
        maximum_rank="max"
    )

    .reset_index()

)

mean_rankings.to_csv(
    MEAN_RANK_FILE,
    index=False
)

print(
    f"[PASS] Mean rankings saved: {MEAN_RANK_FILE}"
)


# ============================================================
# 8. SUBJECT-TO-SUBJECT SPEARMAN CORRELATION
# ============================================================

correlation_records = []

for feature in FEATURES:

    for channel in CHANNELS:

        channel_data = rankings[
            (rankings["feature"] == feature)
            & (rankings["channel"] == channel)
        ]

        rank_matrix = channel_data.pivot(
            index="movement",
            columns="subject",
            values="movement_rank"
        ).reindex(
            index=MOVEMENTS,
            columns=SUBJECTS
        )

        for subject_a, subject_b in combinations(
            SUBJECTS, 2
        ):

            correlation, p_value = spearmanr(
                rank_matrix[subject_a],
                rank_matrix[subject_b]
            )

            correlation_records.append({

                "feature": feature,

                "channel": channel,

                "subject_a": subject_a,

                "subject_b": subject_b,

                "spearman_rho": correlation,

                "p_value": p_value

            })


subject_correlations = pd.DataFrame(
    correlation_records
)

subject_correlations.to_csv(
    SUBJECT_CORRELATION_FILE,
    index=False
)

print(
    "[PASS] Subject correlation results saved"
)


# ============================================================
# 9. RMS VS MAV RANK AGREEMENT
# ============================================================

agreement_records = []

for subject in SUBJECTS:

    for channel in CHANNELS:

        subset = rankings[
            (rankings["subject"] == subject)
            & (rankings["channel"] == channel)
        ]

        rms_ranks = subset[
            subset["feature"] == "RMS"
        ].sort_values("movement")["movement_rank"].to_numpy()

        mav_ranks = subset[
            subset["feature"] == "MAV"
        ].sort_values("movement")["movement_rank"].to_numpy()

        correlation, p_value = spearmanr(
            rms_ranks,
            mav_ranks
        )

        agreement_records.append({

            "subject": subject,

            "channel": channel,

            "rms_mav_spearman_rho": correlation,

            "p_value": p_value

        })


feature_agreement = pd.DataFrame(
    agreement_records
)

feature_agreement.to_csv(
    FEATURE_AGREEMENT_FILE,
    index=False
)

print(
    "[PASS] RMS-MAV agreement results saved"
)


# ============================================================
# 10. CREATE OVERALL SUMMARY
# ============================================================

summary_records = []

for feature in FEATURES:

    feature_corr = subject_correlations[
        subject_correlations["feature"] == feature
    ]

    feature_ranks = mean_rankings[
        mean_rankings["feature"] == feature
    ]

    summary_records.append({

        "feature": feature,

        "subject_pairs_tested": len(feature_corr),

        "mean_subject_spearman_rho":
            feature_corr["spearman_rho"].mean(),

        "std_subject_spearman_rho":
            feature_corr["spearman_rho"].std(),

        "minimum_subject_spearman_rho":
            feature_corr["spearman_rho"].min(),

        "maximum_subject_spearman_rho":
            feature_corr["spearman_rho"].max(),

        "mean_movement_rank_std":
            feature_ranks["std_rank"].mean()

    })


summary = pd.DataFrame(summary_records)

summary.to_csv(
    SUMMARY_FILE,
    index=False
)


# ============================================================
# 11. CREATE MEAN RANKING HEATMAPS
# ============================================================

for feature in FEATURES:

    subset = mean_rankings[
        mean_rankings["feature"] == feature
    ]

    matrix = subset.pivot(
        index="channel",
        columns="movement",
        values="mean_rank"
    ).reindex(
        index=CHANNELS,
        columns=MOVEMENTS
    )

    fig, ax = plt.subplots(figsize=(14, 6))

    image = ax.imshow(
        matrix.to_numpy(),
        aspect="auto",
        interpolation="nearest"
    )

    ax.set_title(
        f"{feature} - Mean Movement Rankings Across Subjects"
    )

    ax.set_xlabel("Movement")
    ax.set_ylabel("EMG Channel")

    ax.set_xticks(range(17))
    ax.set_xticklabels(MOVEMENTS)

    ax.set_yticks(range(12))
    ax.set_yticklabels(
        [f"CH{i}" for i in CHANNELS]
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Mean rank (1 = highest amplitude)"
    )

    plt.tight_layout()

    output_file = (
        PNG_DIR / f"{feature}_mean_movement_rankings.png"
    )

    plt.savefig(output_file, dpi=200)
    plt.close(fig)

    print(
        f"[PASS] Generated: {output_file.name}"
    )


# ============================================================
# 12. CREATE SUBJECT CORRELATION HEATMAPS
# ============================================================

for feature in FEATURES:

    subset = subject_correlations[
        subject_correlations["feature"] == feature
    ]

    matrix = pd.DataFrame(
        np.eye(len(SUBJECTS)),
        index=SUBJECTS,
        columns=SUBJECTS
    )

    for _, row in subset.iterrows():

        matrix.loc[
            row["subject_a"],
            row["subject_b"]
        ] = row["spearman_rho"]

        matrix.loc[
            row["subject_b"],
            row["subject_a"]
        ] = row["spearman_rho"]

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(
        matrix.to_numpy(),
        vmin=-1,
        vmax=1,
        aspect="equal"
    )

    ax.set_title(
        f"{feature} - Subject Ranking Correlation"
    )

    ax.set_xticks(range(len(SUBJECTS)))
    ax.set_xticklabels(SUBJECTS)

    ax.set_yticks(range(len(SUBJECTS)))
    ax.set_yticklabels(SUBJECTS)

    for i in range(len(SUBJECTS)):
        for j in range(len(SUBJECTS)):

            ax.text(
                j,
                i,
                f"{matrix.iloc[i, j]:.2f}",
                ha="center",
                va="center"
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Spearman correlation"
    )

    plt.tight_layout()

    output_file = (
        PNG_DIR / f"{feature}_subject_ranking_correlation.png"
    )

    plt.savefig(output_file, dpi=200)
    plt.close(fig)

    print(
        f"[PASS] Generated: {output_file.name}"
    )


# ============================================================
# 13. VALIDATION
# ============================================================

checks = {

    "Expected 2040 individual ranking records":
        len(rankings) == 2040,

    "Both features present":
        set(rankings["feature"].unique()) == set(FEATURES),

    "Five subjects present":
        rankings["subject"].nunique() == 5,

    "Seventeen movements present":
        rankings["movement"].nunique() == 17,

    "Twelve channels present":
        rankings["channel"].nunique() == 12,

    "No duplicate ranking records":
        not rankings.duplicated(
            ["feature", "subject", "channel", "movement"]
        ).any(),

    "Ranks between 1 and 17":
        rankings["movement_rank"].between(1, 17).all(),

    "Expected 408 mean ranking records":
        len(mean_rankings) == 408,

    "Expected 240 subject correlation records":
        len(subject_correlations) == 240,

    "Expected 60 RMS-MAV agreement records":
        len(feature_agreement) == 60,

    "Correlation values valid":
        subject_correlations[
            "spearman_rho"
        ].between(-1, 1).all(),

    "No missing ranking values":
        rankings.notna().all().all(),

    "Expected four heatmaps":
        all(
            (
                PNG_DIR / f"{feature}_{suffix}.png"
            ).exists()
            for feature in FEATURES
            for suffix in [
                "mean_movement_rankings",
                "subject_ranking_correlation"
            ]
        )

}


print("\n========== VALIDATION ==========")

for name, passed in checks.items():

    print(
        f"[{'PASS' if passed else 'FAIL'}] {name}"
    )


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

print("\n========== RANKING CONSISTENCY SUMMARY ==========")

print(summary.to_string(index=False))

print("\n========== RMS VS MAV AGREEMENT ==========")

print(
    feature_agreement[
        "rms_mav_spearman_rho"
    ].describe()
)

print("\nOUTPUT FILES:")

print(RANKING_FILE)
print(MEAN_RANK_FILE)
print(SUBJECT_CORRELATION_FILE)
print(FEATURE_AGREEMENT_FILE)
print(SUMMARY_FILE)

print(PNG_DIR)

if all(checks.values()):

    print("\nOVERALL RESULT: ALL CHECKS PASSED")

else:

    print("\nOVERALL RESULT: VALIDATION FAILED")