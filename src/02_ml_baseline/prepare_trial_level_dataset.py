from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_DIR
    / "results"
    / "CSV"
    / "multisubject_emg_trial_features.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "datasets"
    / "processed"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "ninapro_db2_emg_ml_dataset.csv"
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

SUBJECTS = ["S1", "S2", "S3", "S4", "S5"]

MOVEMENTS = list(range(1, 18))

REPETITIONS = list(range(1, 7))

CHANNELS = list(range(1, 13))

FEATURES = ["RMS", "MAV"]

TRIAL_KEYS = [
    "subject",
    "movement",
    "repetition"
]

METADATA_COLUMNS = [
    "subject",
    "movement",
    "repetition"
]

EXPECTED_TRIALS = 510

EXPECTED_FEATURES = 24

EXPECTED_COLUMNS = 27


# ============================================================
# 3. LOAD SOURCE DATA
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

print("NINAPRO DB2 - ML DATASET PREPARATION")
print("=" * 60)

print(f"Source records: {len(df)}")


# ============================================================
# 4. VALIDATE SOURCE DATA
# ============================================================

required_columns = (
    TRIAL_KEYS
    + ["channel", "RMS", "MAV"]
)

missing_columns = (
    set(required_columns) - set(df.columns)
)

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if df[required_columns].isna().any().any():
    raise ValueError("Missing source values detected.")

if not np.isfinite(
    df[FEATURES].to_numpy()
).all():
    raise ValueError("Non-finite feature values detected.")

if (df[FEATURES] < 0).any().any():
    raise ValueError("Negative feature values detected.")

if df.duplicated(
    TRIAL_KEYS + ["channel"]
).any():
    raise ValueError("Duplicate trial-channel records detected.")

if set(df["subject"]) != set(SUBJECTS):
    raise ValueError("Unexpected subjects.")

if set(df["movement"]) != set(MOVEMENTS):
    raise ValueError("Unexpected movements.")

if set(df["repetition"]) != set(REPETITIONS):
    raise ValueError("Unexpected repetitions.")

if set(df["channel"]) != set(CHANNELS):
    raise ValueError("Unexpected channels.")

print("[PASS] Source data validation")


# ============================================================
# 5. VALIDATE TRIAL COMPLETENESS
# ============================================================

trial_channel_counts = (
    df.groupby(TRIAL_KEYS)["channel"]
    .nunique()
)

if len(trial_channel_counts) != EXPECTED_TRIALS:
    raise ValueError(
        f"Expected {EXPECTED_TRIALS} trials, "
        f"found {len(trial_channel_counts)}"
    )

if not (trial_channel_counts == 12).all():
    raise ValueError(
        "Some trials do not contain exactly 12 channels."
    )

print("[PASS] All 510 trials contain 12 channels")


# ============================================================
# 6. CREATE WIDE-FORMAT DATASET
# ============================================================

wide_df = df.pivot(
    index=TRIAL_KEYS,
    columns="channel",
    values=FEATURES
)

# Flatten multi-level columns.

wide_df.columns = [
    f"CH{int(channel)}_{feature}"
    for feature, channel in wide_df.columns
]

wide_df = wide_df.reset_index()

# Ensure consistent column ordering.

feature_columns = [
    f"CH{channel}_{feature}"
    for channel in CHANNELS
    for feature in FEATURES
]

wide_df = wide_df[
    METADATA_COLUMNS + feature_columns
]

# Sort rows.

wide_df = wide_df.sort_values(
    TRIAL_KEYS
).reset_index(drop=True)


# ============================================================
# 7. VALIDATE OUTPUT DATASET
# ============================================================

if len(wide_df) != EXPECTED_TRIALS:
    raise ValueError(
        f"Expected 510 rows, got {len(wide_df)}"
    )

if len(feature_columns) != EXPECTED_FEATURES:
    raise ValueError("Unexpected feature count.")

if len(wide_df.columns) != EXPECTED_COLUMNS:
    raise ValueError("Unexpected total column count.")

if wide_df.duplicated(TRIAL_KEYS).any():
    raise ValueError("Duplicate trial rows detected.")

if wide_df[feature_columns].isna().any().any():
    raise ValueError("Missing ML feature values detected.")

if not np.isfinite(
    wide_df[feature_columns].to_numpy()
).all():
    raise ValueError("Non-finite ML features detected.")


# ============================================================
# 8. VALIDATE MOVEMENT DISTRIBUTION
# ============================================================

movement_counts = (
    wide_df.groupby("movement")
    .size()
)

if not (movement_counts == 30).all():
    raise ValueError(
        "Expected 30 trials per movement."
    )


# ============================================================
# 9. SAVE DATASET
# ============================================================

wide_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(f"[PASS] ML dataset saved: {OUTPUT_FILE}")


# ============================================================
# 10. VALIDATION REPORT
# ============================================================

checks = {

    "Expected 510 trials":
        len(wide_df) == 510,

    "Expected 24 feature columns":
        len(feature_columns) == 24,

    "Expected 27 total columns":
        len(wide_df.columns) == 27,

    "Five subjects present":
        wide_df["subject"].nunique() == 5,

    "Seventeen movement classes present":
        wide_df["movement"].nunique() == 17,

    "Six repetitions present":
        wide_df["repetition"].nunique() == 6,

    "No duplicate trials":
        not wide_df.duplicated(TRIAL_KEYS).any(),

    "No missing feature values":
        not wide_df[feature_columns].isna().any().any(),

    "All feature values finite":
        np.isfinite(
            wide_df[feature_columns].to_numpy()
        ).all(),

    "Thirty trials per movement":
        (movement_counts == 30).all(),

    "All 24 feature columns present":
        set(feature_columns).issubset(wide_df.columns)

}


print("\n========== VALIDATION ==========")

for name, passed in checks.items():

    print(
        f"[{'PASS' if passed else 'FAIL'}] {name}"
    )


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n========== DATASET SUMMARY ==========")

print(f"Rows: {len(wide_df)}")
print(f"Columns: {len(wide_df.columns)}")
print(f"Features: {len(feature_columns)}")

print("\nSubject distribution:")

print(
    wide_df["subject"].value_counts().sort_index()
)

print("\nMovement distribution:")

print(
    wide_df["movement"].value_counts().sort_index()
)

print("\nFeature columns:")

print(feature_columns)

print("\nOutput:")

print(OUTPUT_FILE)

if all(checks.values()):

    print("\nOVERALL RESULT: ALL CHECKS PASSED")

else:

    print("\nOVERALL RESULT: VALIDATION FAILED")