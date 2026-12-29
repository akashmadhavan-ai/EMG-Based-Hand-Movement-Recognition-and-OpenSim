from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATASET_FILE = (
    PROJECT_DIR
    / "datasets"
    / "processed"
    / "ninapro_db2_emg_ml_dataset.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "ml"
    / "03_feature_selection"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_SET_FILE = (
    OUTPUT_DIR / "feature_set_definitions.csv"
)

CORRELATION_FILE = (
    OUTPUT_DIR / "rms_mav_feature_correlations.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR / "feature_selection_summary.csv"
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

SUBJECTS = ["S1", "S2", "S3", "S4", "S5"]

CHANNELS = list(range(1, 13))

METADATA = [
    "subject",
    "movement",
    "repetition"
]

RMS_FEATURES = [
    f"CH{i}_RMS" for i in CHANNELS
]

MAV_FEATURES = [
    f"CH{i}_MAV" for i in CHANNELS
]

COMBINED_FEATURES = (
    RMS_FEATURES + MAV_FEATURES
)

FEATURE_SETS = {
    "RMS_ONLY": RMS_FEATURES,
    "MAV_ONLY": MAV_FEATURES,
    "RMS_MAV_COMBINED": COMBINED_FEATURES
}


# ============================================================
# 3. LOAD DATASET
# ============================================================

if not DATASET_FILE.exists():
    raise FileNotFoundError(DATASET_FILE)

df = pd.read_csv(DATASET_FILE)

print("ML-03 FEATURE CONFIGURATION ANALYSIS")
print("=" * 60)

print(f"Dataset: {DATASET_FILE}")
print(f"Records: {len(df)}")


# ============================================================
# 4. DATASET VALIDATION
# ============================================================

required_columns = (
    METADATA + COMBINED_FEATURES
)

missing_columns = (
    set(required_columns) - set(df.columns)
)

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if len(df) != 510:
    raise ValueError(
        f"Expected 510 trials, found {len(df)}"
    )

if df[required_columns].isna().any().any():
    raise ValueError("Missing values detected.")

if not np.isfinite(
    df[COMBINED_FEATURES].to_numpy()
).all():
    raise ValueError("Non-finite feature values detected.")

if set(df["subject"].unique()) != set(SUBJECTS):
    raise ValueError("Unexpected subjects.")

if df.duplicated(METADATA).any():
    raise ValueError("Duplicate trial identifiers detected.")

print("[PASS] Dataset validation")


# ============================================================
# 5. DEFINE FEATURE CONFIGURATIONS
# ============================================================

feature_set_records = []

for set_name, columns in FEATURE_SETS.items():

    feature_set_records.append({

        "feature_set": set_name,

        "feature_count": len(columns),

        "feature_columns": ";".join(columns),

        "description": {
            "RMS_ONLY": "Twelve RMS features",
            "MAV_ONLY": "Twelve MAV features",
            "RMS_MAV_COMBINED": "Twelve RMS and twelve MAV features"
        }[set_name]

    })


feature_set_df = pd.DataFrame(
    feature_set_records
)

feature_set_df.to_csv(
    FEATURE_SET_FILE,
    index=False
)

print(
    f"[PASS] Feature configurations saved: {FEATURE_SET_FILE}"
)


# ============================================================
# 6. CALCULATE WITHIN-SUBJECT RMS-MAV CORRELATIONS
# ============================================================

correlation_records = []

for subject in SUBJECTS:

    subject_data = df[
        df["subject"] == subject
    ]

    for channel in CHANNELS:

        rms_column = f"CH{channel}_RMS"

        mav_column = f"CH{channel}_MAV"

        rms_values = subject_data[
            rms_column
        ].to_numpy()

        mav_values = subject_data[
            mav_column
        ].to_numpy()

        pearson_r, pearson_p = pearsonr(
            rms_values,
            mav_values
        )

        spearman_rho, spearman_p = spearmanr(
            rms_values,
            mav_values
        )

        correlation_records.append({

            "subject": subject,

            "channel": channel,

            "pearson_r": pearson_r,

            "pearson_p": pearson_p,

            "spearman_rho": spearman_rho,

            "spearman_p": spearman_p

        })


correlations = pd.DataFrame(
    correlation_records
)

correlations.to_csv(
    CORRELATION_FILE,
    index=False
)

print(
    f"[PASS] Correlations saved: {CORRELATION_FILE}"
)


# ============================================================
# 7. FEATURE CORRELATION SUMMARY
# ============================================================

summary = (

    correlations.groupby("subject")

    .agg(

        mean_pearson_r=("pearson_r", "mean"),

        mean_spearman_rho=("spearman_rho", "mean"),

        minimum_pearson_r=("pearson_r", "min"),

        maximum_pearson_r=("pearson_r", "max"),

        minimum_spearman_rho=("spearman_rho", "min"),

        maximum_spearman_rho=("spearman_rho", "max")

    )

    .reset_index()

)

summary.to_csv(
    SUMMARY_FILE,
    index=False
)

print(
    f"[PASS] Summary saved: {SUMMARY_FILE}"
)


# ============================================================
# 8. VALIDATION
# ============================================================

checks = {

    "510 trials present":
        len(df) == 510,

    "Five subjects present":
        df["subject"].nunique() == 5,

    "Twelve RMS features defined":
        len(RMS_FEATURES) == 12,

    "Twelve MAV features defined":
        len(MAV_FEATURES) == 12,

    "Twenty-four combined features defined":
        len(COMBINED_FEATURES) == 24,

    "Three feature configurations defined":
        len(FEATURE_SETS) == 3,

    "Expected 60 correlation records":
        len(correlations) == 60,

    "No missing correlation values":
        correlations.notna().all().all(),

    "Correlation values within valid range":
        correlations[
            ["pearson_r", "spearman_rho"]
        ].apply(
            lambda column: column.between(-1, 1).all()
        ).all(),

    "Three feature configurations saved":
        len(feature_set_df) == 3

}


print("\n========== VALIDATION ==========")

for name, passed in checks.items():

    print(
        f"[{'PASS' if passed else 'FAIL'}] {name}"
    )


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n========== FEATURE CONFIGURATIONS ==========")

print(
    feature_set_df[
        ["feature_set", "feature_count", "description"]
    ].to_string(index=False)
)

print("\n========== SUBJECT CORRELATION SUMMARY ==========")

print(summary.to_string(index=False))

print("\n========== OVERALL CORRELATION ==========")

print(
    correlations[
        ["pearson_r", "spearman_rho"]
    ].mean()
)

print("\nOUTPUT FILES:")

print(FEATURE_SET_FILE)
print(CORRELATION_FILE)
print(SUMMARY_FILE)

if all(checks.values()):

    print("\nOVERALL RESULT: ALL CHECKS PASSED")

else:

    print("\nOVERALL RESULT: VALIDATION FAILED")