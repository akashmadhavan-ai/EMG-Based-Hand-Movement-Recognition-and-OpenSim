from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS
# ============================================================

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

CSV_DIR = RESULTS_DIR / "CSV"
PNG_DIR = RESULTS_DIR / "PNG"

CSV_DIR.mkdir(parents=True, exist_ok=True)
PNG_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = CSV_DIR / "multisubject_emg_feature_summary.csv"


# ============================================================
# 2. EXPECTED DATASET CONFIGURATION
# ============================================================

EXPECTED_SUBJECTS = 5
EXPECTED_MOVEMENTS = 17
EXPECTED_CHANNELS = 12

EXPECTED_SUBJECT_IDS = {
    "S1", "S2", "S3", "S4", "S5"
}


# ============================================================
# 3. LOAD DATA
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

print("Starting cross-subject EMG analysis...")

print(f"Input file: {INPUT_FILE}")
print(f"Total records: {len(df)}")


# ============================================================
# 4. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "subject",
    "movement",
    "channel",
    "mean_RMS",
    "mean_MAV"
]

missing_columns = set(required_columns) - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# 5. BASIC DATA VALIDATION
# ============================================================

# Check duplicate subject-movement-channel records

duplicates = df.duplicated(
    subset=["subject", "movement", "channel"]
)

if duplicates.any():
    raise ValueError(
        f"Found {duplicates.sum()} duplicate "
        "subject-movement-channel records."
    )


# Check missing feature values

if df[
    ["mean_RMS", "mean_MAV"]
].isna().any().any():

    raise ValueError(
        "Missing RMS or MAV values found."
    )


# Check finite and nonnegative feature values

feature_values = df[
    ["mean_RMS", "mean_MAV"]
].to_numpy()

if not np.isfinite(feature_values).all():
    raise ValueError(
        "Infinite or invalid feature values found."
    )

if (feature_values < 0).any():
    raise ValueError(
        "Negative RMS or MAV values found."
    )


# Check expected subject IDs

actual_subjects = set(
    df["subject"].unique()
)

if actual_subjects != EXPECTED_SUBJECT_IDS:
    raise ValueError(
        f"Unexpected subject IDs. "
        f"Expected: {EXPECTED_SUBJECT_IDS}, "
        f"Found: {actual_subjects}"
    )


# ============================================================
# 6. CHECK SUBJECT REPRESENTATION
# ============================================================

group_counts = (
    df.groupby(
        ["movement", "channel"]
    )["subject"]
    .nunique()
)

if not (
    group_counts == EXPECTED_SUBJECTS
).all():

    raise ValueError(
        "Some movement-channel groups "
        "do not contain all five subjects."
    )


# ============================================================
# 7. CROSS-SUBJECT STATISTICS
# ============================================================

cross_subject = (
    df.groupby(
        ["movement", "channel"]
    )
    .agg(
        subject_count=("subject", "nunique"),

        cross_subject_mean_RMS=(
            "mean_RMS", "mean"
        ),

        cross_subject_std_RMS=(
            "mean_RMS", "std"
        ),

        cross_subject_mean_MAV=(
            "mean_MAV", "mean"
        ),

        cross_subject_std_MAV=(
            "mean_MAV", "std"
        )
    )
    .reset_index()
)


# ============================================================
# 8. COEFFICIENT OF VARIATION
# ============================================================

cross_subject["CV_RMS_percent"] = (
    cross_subject["cross_subject_std_RMS"]
    /
    cross_subject["cross_subject_mean_RMS"].replace(
        0, np.nan
    )
) * 100


cross_subject["CV_MAV_percent"] = (
    cross_subject["cross_subject_std_MAV"]
    /
    cross_subject["cross_subject_mean_MAV"].replace(
        0, np.nan
    )
) * 100


# ============================================================
# 9. SAVE CROSS-SUBJECT STATISTICS
# ============================================================

summary_file = (
    CSV_DIR / "cross_subject_emg_statistics.csv"
)

cross_subject.to_csv(
    summary_file,
    index=False
)

print(f"\nSaved cross-subject statistics: {summary_file}")


# ============================================================
# 10. INDIVIDUAL SUBJECT COMPARISON MATRICES
# ============================================================

rms_matrix = df.pivot(
    index=["movement", "channel"],
    columns="subject",
    values="mean_RMS"
)

mav_matrix = df.pivot(
    index=["movement", "channel"],
    columns="subject",
    values="mean_MAV"
)


# Arrange subject columns consistently

subject_order = sorted(EXPECTED_SUBJECT_IDS)

rms_matrix = rms_matrix[subject_order]
mav_matrix = mav_matrix[subject_order]


rms_matrix.to_csv(
    CSV_DIR / "cross_subject_individual_rms_matrix.csv"
)

mav_matrix.to_csv(
    CSV_DIR / "cross_subject_individual_mav_matrix.csv"
)

print("Saved individual subject comparison matrices.")


# ============================================================
# 11. CREATE HEATMAP MATRICES
# ============================================================

mean_rms_matrix = cross_subject.pivot(
    index="movement",
    columns="channel",
    values="cross_subject_mean_RMS"
)

mean_mav_matrix = cross_subject.pivot(
    index="movement",
    columns="channel",
    values="cross_subject_mean_MAV"
)

cv_rms_matrix = cross_subject.pivot(
    index="movement",
    columns="channel",
    values="CV_RMS_percent"
)

cv_mav_matrix = cross_subject.pivot(
    index="movement",
    columns="channel",
    values="CV_MAV_percent"
)


# ============================================================
# 12. HEATMAP GENERATION FUNCTION
# ============================================================

def create_heatmap(
    matrix,
    title,
    filename,
    colorbar_label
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

    colorbar.set_label(
        colorbar_label
    )

    plt.tight_layout()

    # Save heatmaps inside PNG folder

    output = PNG_DIR / filename

    plt.savefig(
        output,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved heatmap: {output}")


# ============================================================
# 13. GENERATE FOUR HEATMAPS
# ============================================================

create_heatmap(
    mean_rms_matrix,
    "Cross-Subject Mean RMS",
    "cross_subject_mean_rms_heatmap.png",
    "Mean RMS"
)

create_heatmap(
    mean_mav_matrix,
    "Cross-Subject Mean MAV",
    "cross_subject_mean_mav_heatmap.png",
    "Mean MAV"
)

create_heatmap(
    cv_rms_matrix,
    "Cross-Subject RMS Variability",
    "cross_subject_rms_cv_heatmap.png",
    "CV (%)"
)

create_heatmap(
    cv_mav_matrix,
    "Cross-Subject MAV Variability",
    "cross_subject_mav_cv_heatmap.png",
    "CV (%)"
)


# ============================================================
# 14. SUBJECT-WISE OVERALL STATISTICS
# ============================================================

subject_summary = (
    df.groupby("subject")
    .agg(
        average_RMS=("mean_RMS", "mean"),
        average_MAV=("mean_MAV", "mean")
    )
    .reset_index()
)


subject_summary.to_csv(
    CSV_DIR / "cross_subject_overall_summary.csv",
    index=False
)

print("\nSaved subject-wise overall summary.")


# ============================================================
# 15. VALIDATION
# ============================================================

checks = {

    "All five expected subjects present":
        actual_subjects == EXPECTED_SUBJECT_IDS,

    "All 17 movements present":
        df["movement"].nunique() == EXPECTED_MOVEMENTS,

    "All 12 channels present":
        df["channel"].nunique() == EXPECTED_CHANNELS,

    "204 movement-channel groups":
        len(cross_subject) == (
            EXPECTED_MOVEMENTS * EXPECTED_CHANNELS
        ),

    "Five subjects in every group":
        (
            cross_subject["subject_count"]
            == EXPECTED_SUBJECTS
        ).all(),

    "No missing RMS or MAV":
        df[
            ["mean_RMS", "mean_MAV"]
        ].notna().all().all(),

    "All feature values finite and nonnegative":
        np.isfinite(
            df[
                ["mean_RMS", "mean_MAV"]
            ].to_numpy()
        ).all()
        and (
            df[
                ["mean_RMS", "mean_MAV"]
            ] >= 0
        ).all().all(),

    "No duplicate subject-movement-channel records":
        not duplicates.any()

}


print("\n========== VALIDATION ==========")

for name, passed in checks.items():

    print(
        f"[{'PASS' if passed else 'FAIL'}] {name}"
    )


# ============================================================
# 16. SUBJECT SUMMARY
# ============================================================

print("\n========== SUBJECT SUMMARY ==========")

print(
    subject_summary.to_string(
        index=False
    )
)


# ============================================================
# 17. CROSS-SUBJECT SUMMARY
# ============================================================

print("\n========== CROSS-SUBJECT SUMMARY ==========")

print(
    cross_subject[
        [
            "cross_subject_mean_RMS",
            "CV_RMS_percent",
            "cross_subject_mean_MAV",
            "CV_MAV_percent"
        ]
    ].describe().to_string()
)


# ============================================================
# 18. FINAL RESULT
# ============================================================

print("\n========== FINAL RESULT ==========")

if all(checks.values()):

    print(
        "OVERALL RESULT: ALL CHECKS PASSED"
    )

else:

    print(
        "OVERALL RESULT: VALIDATION FAILED"
    )


print("\nAnalysis completed.")

