from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_DIR / "results"

CSV_DIR = RESULTS_DIR / "CSV"
PNG_DIR = RESULTS_DIR / "PNG"

CSV_DIR.mkdir(parents=True, exist_ok=True)
PNG_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = CSV_DIR / "multisubject_emg_normalized_features.csv"


# ============================================================
# 2. DATASET CONFIGURATION
# ============================================================

EXPECTED_SUBJECTS = 5
EXPECTED_MOVEMENTS = 17
EXPECTED_CHANNELS = 12
EXPECTED_REPETITIONS = 6

EXPECTED_SUBJECT_IDS = {
    "S1", "S2", "S3", "S4", "S5"
}

FEATURE_COLUMNS = [
    "RMS",
    "MAV",
    "RMS_rest_ratio",
    "MAV_rest_ratio",
    "RMS_zscore",
    "MAV_zscore",
    "RMS_minmax",
    "MAV_minmax"
]


# ============================================================
# 3. LOAD DATA
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

print("Starting normalized EMG statistical analysis...")

print(f"Input file: {INPUT_FILE}")
print(f"Total records: {len(df)}")


# ============================================================
# 4. INPUT VALIDATION
# ============================================================

required_columns = [
    "subject",
    "movement",
    "repetition",
    "channel"
] + FEATURE_COLUMNS

missing_columns = (
    set(required_columns) - set(df.columns)
)

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if df[FEATURE_COLUMNS].isna().any().any():
    raise ValueError(
        "Missing feature values detected."
    )

if not np.isfinite(
    df[FEATURE_COLUMNS].to_numpy()
).all():
    raise ValueError(
        "Non-finite feature values detected."
    )

if df.duplicated(
    ["subject", "movement", "repetition", "channel"]
).any():
    raise ValueError(
        "Duplicate feature records detected."
    )


# ============================================================
# 5. AGGREGATE SIX REPETITIONS
# ============================================================

subject_summary = (
    df.groupby(
        ["subject", "movement", "channel"]
    )[FEATURE_COLUMNS]
    .mean()
    .reset_index()
)

subject_summary.to_csv(
    CSV_DIR / "normalized_emg_subject_movement_summary.csv",
    index=False
)

print(
    "\nSubject-level movement summaries generated."
)


# ============================================================
# 6. CROSS-SUBJECT STATISTICAL COMPARISON
# ============================================================

cross_subject = (
    subject_summary
    .groupby(
        ["movement", "channel"]
    )
    .agg(

        subject_count=("subject", "nunique"),

        raw_RMS_mean=("RMS", "mean"),
        raw_RMS_std=("RMS", "std"),

        raw_MAV_mean=("MAV", "mean"),
        raw_MAV_std=("MAV", "std"),

        rest_RMS_mean=("RMS_rest_ratio", "mean"),
        rest_RMS_std=("RMS_rest_ratio", "std"),

        rest_MAV_mean=("MAV_rest_ratio", "mean"),
        rest_MAV_std=("MAV_rest_ratio", "std"),

        zscore_RMS_std=("RMS_zscore", "std"),
        zscore_MAV_std=("MAV_zscore", "std"),

        minmax_RMS_std=("RMS_minmax", "std"),
        minmax_MAV_std=("MAV_minmax", "std")

    )
    .reset_index()
)


# ============================================================
# 7. COEFFICIENT OF VARIATION
# ============================================================

for feature in [
    "raw_RMS",
    "raw_MAV",
    "rest_RMS",
    "rest_MAV"
]:

    cross_subject[f"{feature}_CV_percent"] = (

        cross_subject[f"{feature}_std"]

        / cross_subject[f"{feature}_mean"].replace(
            0, np.nan
        )

    ) * 100


cross_subject.to_csv(
    CSV_DIR / "normalized_emg_cross_subject_statistics.csv",
    index=False
)


# ============================================================
# 8. SUBJECT-LEVEL VARIABILITY SUMMARY
# ============================================================

variability_summary = pd.DataFrame({

    "feature": [

        "Raw RMS",
        "Rest-normalized RMS",
        "Z-score RMS",
        "Min-Max RMS",

        "Raw MAV",
        "Rest-normalized MAV",
        "Z-score MAV",
        "Min-Max MAV"

    ],

    "mean_cross_subject_SD": [

        cross_subject["raw_RMS_std"].mean(),
        cross_subject["rest_RMS_std"].mean(),
        cross_subject["zscore_RMS_std"].mean(),
        cross_subject["minmax_RMS_std"].mean(),

        cross_subject["raw_MAV_std"].mean(),
        cross_subject["rest_MAV_std"].mean(),
        cross_subject["zscore_MAV_std"].mean(),
        cross_subject["minmax_MAV_std"].mean()

    ]

})

variability_summary.to_csv(
    CSV_DIR / "normalized_emg_variability_comparison.csv",
    index=False
)


# ============================================================
# 9. HEATMAP GENERATION FUNCTION
# ============================================================

def create_heatmap(
    matrix,
    title,
    filename,
    label
):

    fig, ax = plt.subplots(
        figsize=(13, 8)
    )

    image = ax.imshow(
        matrix.values,
        aspect="auto",
        interpolation="nearest"
    )

    ax.set_title(title)

    ax.set_xlabel("EMG Channel")
    ax.set_ylabel("Movement")

    ax.set_xticks(
        range(len(matrix.columns))
    )

    ax.set_xticklabels(
        matrix.columns
    )

    ax.set_yticks(
        range(len(matrix.index))
    )

    ax.set_yticklabels(
        matrix.index
    )

    colorbar = fig.colorbar(
        image,
        ax=ax
    )

    colorbar.set_label(label)

    plt.tight_layout()

    output = PNG_DIR / filename

    plt.savefig(
        output,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved heatmap: {output}")


# ============================================================
# 10. GENERATE EIGHT HEATMAPS
# ============================================================

heatmap_features = {

    "RMS": (
        "Raw RMS",
        "normalized_raw_rms_heatmap.png"
    ),

    "RMS_rest_ratio": (
        "Rest-normalized RMS",
        "normalized_rest_rms_heatmap.png"
    ),

    "RMS_zscore": (
        "Z-score RMS",
        "normalized_zscore_rms_heatmap.png"
    ),

    "RMS_minmax": (
        "Min-Max RMS",
        "normalized_minmax_rms_heatmap.png"
    ),

    "MAV": (
        "Raw MAV",
        "normalized_raw_mav_heatmap.png"
    ),

    "MAV_rest_ratio": (
        "Rest-normalized MAV",
        "normalized_rest_mav_heatmap.png"
    ),

    "MAV_zscore": (
        "Z-score MAV",
        "normalized_zscore_mav_heatmap.png"
    ),

    "MAV_minmax": (
        "Min-Max MAV",
        "normalized_minmax_mav_heatmap.png"
    )

}


for feature, (title, filename) in heatmap_features.items():

    heatmap_data = (

        subject_summary

        .groupby(
            ["movement", "channel"]
        )[feature]

        .mean()

        .reset_index()

    )

    matrix = heatmap_data.pivot(
        index="movement",
        columns="channel",
        values=feature
    )

    matrix = matrix.sort_index().sort_index(axis=1)

    create_heatmap(
        matrix,
        f"Cross-Subject {title}",
        filename,
        title
    )


# ============================================================
# 11. SUBJECT DISTRIBUTION COMPARISON
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 9)
)

plot_features = [

    ("RMS", "Raw RMS"),

    ("RMS_rest_ratio", "Rest-normalized RMS"),

    ("RMS_zscore", "Z-score RMS"),

    ("RMS_minmax", "Min-Max RMS")

]

subjects = sorted(
    subject_summary["subject"].unique()
)


for ax, (column, title) in zip(
    axes.flat,
    plot_features
):

    values = [

        subject_summary.loc[
            subject_summary["subject"] == subject,
            column
        ].values

        for subject in subjects

    ]

    ax.boxplot(values)

    ax.set_title(title)

    ax.set_xlabel("Subject")
    ax.set_ylabel("Feature value")

    ax.set_xticks(
        range(1, len(subjects) + 1)
    )

    ax.set_xticklabels(subjects)


plt.tight_layout()

distribution_output = (
    PNG_DIR / "normalized_emg_subject_distributions.png"
)

plt.savefig(
    distribution_output,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    f"Saved distribution plot: {distribution_output}"
)


# ============================================================
# 12. MOVEMENT PROFILE CORRELATIONS
# ============================================================

correlation_records = []

correlation_features = [

    "RMS",
    "RMS_rest_ratio",
    "RMS_zscore",
    "RMS_minmax"

]


for feature in correlation_features:

    matrix = subject_summary.pivot(

        index=["movement", "channel"],

        columns="subject",

        values=feature

    )

    matrix = matrix[sorted(matrix.columns)]

    correlation = matrix.corr(
        method="pearson"
    )

    correlation.to_csv(
        CSV_DIR / f"{feature}_subject_correlation.csv"
    )

    for i, subject_a in enumerate(
        correlation.columns
    ):

        for subject_b in correlation.columns[i + 1:]:

            correlation_records.append({

                "feature": feature,

                "subject_a": subject_a,

                "subject_b": subject_b,

                "correlation": correlation.loc[
                    subject_a,
                    subject_b
                ]

            })


correlation_df = pd.DataFrame(
    correlation_records
)

correlation_df.to_csv(
    CSV_DIR / "normalized_emg_subject_correlations.csv",
    index=False
)


# ============================================================
# 13. VALIDATION
# ============================================================

checks = {

    "Five expected subjects present":

        set(subject_summary["subject"].unique())
        == EXPECTED_SUBJECT_IDS,


    "17 movements present":

        subject_summary["movement"].nunique()
        == EXPECTED_MOVEMENTS,


    "12 channels present":

        subject_summary["channel"].nunique()
        == EXPECTED_CHANNELS,


    "1020 subject-movement-channel records":

        len(subject_summary)
        == (
            EXPECTED_SUBJECTS
            * EXPECTED_MOVEMENTS
            * EXPECTED_CHANNELS
        ),


    "204 movement-channel groups":

        len(cross_subject)
        == EXPECTED_MOVEMENTS * EXPECTED_CHANNELS,


    "Five subjects in every group":

        (
            cross_subject["subject_count"]
            == EXPECTED_SUBJECTS
        ).all(),


    "No missing feature values":

        subject_summary[
            FEATURE_COLUMNS
        ].notna().all().all(),


    "All feature values finite":

        np.isfinite(
            subject_summary[
                FEATURE_COLUMNS
            ].to_numpy()
        ).all(),


    "No duplicate subject-movement-channel records":

        not subject_summary.duplicated(
            ["subject", "movement", "channel"]
        ).any()

}


# ============================================================
# 14. PRINT VALIDATION
# ============================================================

print(
    "\n========== VALIDATION =========="
)

for name, passed in checks.items():

    print(
        f"[{'PASS' if passed else 'FAIL'}] {name}"
    )


# ============================================================
# 15. VARIABILITY SUMMARY
# ============================================================

print(
    "\n========== VARIABILITY COMPARISON =========="
)

print(
    variability_summary.to_string(
        index=False
    )
)


# ============================================================
# 16. SUBJECT CORRELATION SUMMARY
# ============================================================

print(
    "\n========== SUBJECT CORRELATIONS =========="
)

print(

    correlation_df.groupby("feature")["correlation"]

    .agg([
        "mean",
        "std",
        "min",
        "max"
    ])

    .to_string()

)


# ============================================================
# 17. FINAL RESULT
# ============================================================

print(
    "\n========== FINAL RESULT =========="
)

if all(checks.values()):

    print(
        "OVERALL RESULT: ALL CHECKS PASSED"
    )

else:

    print(
        "OVERALL RESULT: VALIDATION FAILED"
    )


print(
    "\nAnalysis completed."
)

