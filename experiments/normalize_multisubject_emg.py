from pathlib import Path

import numpy as np
import pandas as pd

from scipy.io import loadmat


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_DIR / "results"
RAW_DIR = PROJECT_DIR / "datasets" / "raw"

CSV_DIR = RESULTS_DIR / "CSV"
NPY_DIR = RESULTS_DIR / "NPY"

CSV_DIR.mkdir(parents=True, exist_ok=True)


FEATURE_FILE = CSV_DIR / "multisubject_emg_trial_features.csv"

BOUNDARY_FILE = CSV_DIR / "multisubject_trial_boundaries.csv"


# ============================================================
# 2. DATASET CONFIGURATION
# ============================================================

SUBJECTS = ["S1", "S2", "S3", "S4", "S5"]

EXPECTED_SUBJECTS = 5
EXPECTED_MOVEMENTS = 17
EXPECTED_REPETITIONS = 6
EXPECTED_CHANNELS = 12

EXPECTED_RECORDS = (
    EXPECTED_SUBJECTS
    * EXPECTED_MOVEMENTS
    * EXPECTED_REPETITIONS
    * EXPECTED_CHANNELS
)


# ============================================================
# 3. LOAD INPUT DATA
# ============================================================

print("Starting multi-subject EMG normalization...")

for file in [FEATURE_FILE, BOUNDARY_FILE]:

    if not file.exists():
        raise FileNotFoundError(
            f"Required file not found: {file}"
        )

features = pd.read_csv(FEATURE_FILE)

boundaries = pd.read_csv(BOUNDARY_FILE)

print(f"Feature records loaded: {len(features)}")
print(f"Trial boundary records loaded: {len(boundaries)}")


# ============================================================
# 4. INPUT VALIDATION
# ============================================================

required_columns = [
    "subject",
    "movement",
    "repetition",
    "channel",
    "RMS",
    "MAV"
]

missing_columns = (
    set(required_columns) - set(features.columns)
)

if missing_columns:
    raise ValueError(
        f"Missing feature columns: {missing_columns}"
    )


if features[
    ["RMS", "MAV"]
].isna().any().any():

    raise ValueError(
        "Missing RMS or MAV values detected."
    )


feature_values = features[
    ["RMS", "MAV"]
].to_numpy()

if not np.isfinite(feature_values).all():
    raise ValueError(
        "Non-finite RMS or MAV values detected."
    )


if (feature_values < 0).any():
    raise ValueError(
        "Negative RMS or MAV values detected."
    )


if len(features) != EXPECTED_RECORDS:
    raise ValueError(
        f"Expected {EXPECTED_RECORDS} records, "
        f"found {len(features)}."
    )


if features.duplicated(
    ["subject", "movement", "repetition", "channel"]
).any():

    raise ValueError(
        "Duplicate subject-movement-repetition-channel records."
    )


# ============================================================
# 5. CALCULATE RESTING EMG BASELINES
# ============================================================

rest_records = []


for subject in SUBJECTS:

    print(f"\nProcessing {subject}")

    filtered_file = (
        NPY_DIR / f"{subject}_E1_filtered.npy"
    )

    raw_file = (
        RAW_DIR / f"{subject}_E1_A1.mat"
    )

    if not filtered_file.exists():
        raise FileNotFoundError(
            f"Filtered EMG file not found: {filtered_file}"
        )

    if not raw_file.exists():
        raise FileNotFoundError(
            f"Raw MAT file not found: {raw_file}"
        )

    # Load filtered EMG
    emg = np.load(
        filtered_file,
        mmap_mode="r"
    )

    # Load refined movement labels
    labels = loadmat(
        raw_file,
        variable_names=["restimulus"]
    )["restimulus"].ravel()

    # Validate dimensions
    if emg.ndim != 2:
        raise ValueError(
            f"{subject}: EMG data must be two-dimensional."
        )

    if emg.shape[0] != len(labels):
        raise ValueError(
            f"{subject}: EMG and label sample counts differ."
        )

    if emg.shape[1] != EXPECTED_CHANNELS:
        raise ValueError(
            f"{subject}: Expected {EXPECTED_CHANNELS} channels."
        )

    # Identify resting samples
    rest_mask = labels == 0

    rest_sample_count = int(rest_mask.sum())

    if rest_sample_count == 0:
        raise ValueError(
            f"{subject}: No resting samples found."
        )

    # Extract resting EMG
    rest_signal = emg[rest_mask, :]

    # Convert to float64 for calculations
    rest_signal = rest_signal.astype(
        np.float64
    )

    # Calculate RMS baseline
    rest_rms = np.sqrt(
        np.mean(
            np.square(rest_signal),
            axis=0
        )
    )

    # Calculate MAV baseline
    rest_mav = np.mean(
        np.abs(rest_signal),
        axis=0
    )

    if not np.isfinite(rest_rms).all():
        raise ValueError(
            f"{subject}: Invalid resting RMS values."
        )

    if not np.isfinite(rest_mav).all():
        raise ValueError(
            f"{subject}: Invalid resting MAV values."
        )

    if (rest_rms <= 0).any() or (rest_mav <= 0).any():
        raise ValueError(
            f"{subject}: Zero or negative resting baseline."
        )

    # Store channel-level baseline values
    for channel in range(EXPECTED_CHANNELS):

        rest_records.append({

            "subject": subject,

            "channel": channel + 1,

            "rest_RMS": float(
                rest_rms[channel]
            ),

            "rest_MAV": float(
                rest_mav[channel]
            ),

            "rest_samples": rest_sample_count

        })

    print(
        f"Rest samples: {rest_sample_count}"
    )

    print(
        f"Rest RMS range: "
        f"{rest_rms.min():.8e} - "
        f"{rest_rms.max():.8e}"
    )

    del rest_signal
    del emg


# ============================================================
# 6. SAVE RESTING BASELINES
# ============================================================

rest_df = pd.DataFrame(
    rest_records
)

rest_file = (
    CSV_DIR / "multisubject_rest_baselines.csv"
)

rest_df.to_csv(
    rest_file,
    index=False
)

print(
    f"\nResting baselines saved: {rest_file}"
)


# ============================================================
# 7. MERGE RESTING BASELINES
# ============================================================

normalized = features.merge(

    rest_df,

    on=["subject", "channel"],

    how="left",

    validate="many_to_one"

)


if len(normalized) != len(features):
    raise ValueError(
        "Feature count changed during baseline merge."
    )


baseline_columns = [
    "rest_RMS",
    "rest_MAV"
]

if normalized[
    baseline_columns
].isna().any().any():

    raise ValueError(
        "Missing resting baseline values after merge."
    )


if (
    normalized[baseline_columns] <= 0
).any().any():

    raise ValueError(
        "Zero or negative resting baseline detected."
    )


# ============================================================
# 8. REST-BASELINE NORMALIZATION
# ============================================================

normalized["RMS_rest_ratio"] = (

    normalized["RMS"]

    / normalized["rest_RMS"]

)


normalized["MAV_rest_ratio"] = (

    normalized["MAV"]

    / normalized["rest_MAV"]

)


print("\nRest-baseline normalization completed.")


# ============================================================
# 9. Z-SCORE NORMALIZATION
# ============================================================

for feature in ["RMS", "MAV"]:

    groups = normalized.groupby(
        ["subject", "channel"]
    )[feature]

    group_mean = groups.transform(
        "mean"
    )

    group_std = groups.transform(
        "std"
    )

    if (
        group_std <= 0
    ).any() or group_std.isna().any():

        raise ValueError(
            f"Invalid standard deviation for {feature}."
        )

    normalized[f"{feature}_zscore"] = (

        (normalized[feature] - group_mean)

        / group_std

    )


print("Z-score normalization completed.")


# ============================================================
# 10. MIN-MAX NORMALIZATION
# ============================================================

for feature in ["RMS", "MAV"]:

    groups = normalized.groupby(
        ["subject", "channel"]
    )[feature]

    group_min = groups.transform(
        "min"
    )

    group_max = groups.transform(
        "max"
    )

    denominator = (
        group_max - group_min
    )

    if (
        denominator <= 0
    ).any():

        raise ValueError(
            f"Invalid Min-Max range for {feature}."
        )

    normalized[f"{feature}_minmax"] = (

        (normalized[feature] - group_min)

        / denominator

    )


print("Min-Max normalization completed.")


# ============================================================
# 11. SAVE NORMALIZED DATASET
# ============================================================

output_file = (

    CSV_DIR

    / "multisubject_emg_normalized_features.csv"

)

normalized.to_csv(
    output_file,
    index=False
)

print(
    f"\nNormalized dataset saved: {output_file}"
)


# ============================================================
# 12. VALIDATION
# ============================================================

normalized_columns = [

    "RMS_rest_ratio",

    "MAV_rest_ratio",

    "RMS_zscore",

    "MAV_zscore",

    "RMS_minmax",

    "MAV_minmax"

]


checks = {

    "Expected 6120 feature records":

        len(normalized) == EXPECTED_RECORDS,


    "Expected 60 resting baselines":

        len(rest_df) == (
            EXPECTED_SUBJECTS
            * EXPECTED_CHANNELS
        ),


    "All five subjects present":

        set(normalized["subject"].unique())
        == set(SUBJECTS),


    "All 17 movements present":

        normalized["movement"].nunique()
        == EXPECTED_MOVEMENTS,


    "All 12 channels present":

        normalized["channel"].nunique()
        == EXPECTED_CHANNELS,


    "No duplicate feature records":

        not normalized.duplicated(
            [
                "subject",
                "movement",
                "repetition",
                "channel"
            ]
        ).any(),


    "No missing normalized values":

        normalized[
            normalized_columns
        ].notna().all().all(),


    "All normalized values finite":

        np.isfinite(
            normalized[
                normalized_columns
            ].to_numpy()
        ).all(),


    "Rest ratios nonnegative":

        (
            normalized[
                [
                    "RMS_rest_ratio",
                    "MAV_rest_ratio"
                ]
            ] >= 0
        ).all().all(),


    "Min-Max values between 0 and 1":

        (
            normalized[
                [
                    "RMS_minmax",
                    "MAV_minmax"
                ]
            ].ge(-1e-10).all().all()

            and

            normalized[
                [
                    "RMS_minmax",
                    "MAV_minmax"
                ]
            ].le(1 + 1e-10).all().all()
        ),


    "Original RMS and MAV preserved":

        normalized[
            ["RMS", "MAV"]
        ].equals(
            features[
                ["RMS", "MAV"]
            ]
        )

}


# ============================================================
# 13. PRINT VALIDATION RESULTS
# ============================================================

print(
    "\n========== NORMALIZATION VALIDATION =========="
)

for name, passed in checks.items():

    print(
        f"[{'PASS' if passed else 'FAIL'}] {name}"
    )


# ============================================================
# 14. NORMALIZED FEATURE SUMMARY
# ============================================================

print(
    "\n========== NORMALIZED FEATURE SUMMARY =========="
)

print(

    normalized[
        normalized_columns
    ]

    .describe()

    .to_string()

)


# ============================================================
# 15. FINAL RESULT
# ============================================================

print(
    "\n========== FINAL RESULT =========="
)

print(
    f"Rest baselines: {rest_file}"
)

print(
    f"Normalized features: {output_file}"
)

if all(checks.values()):

    print(
        "\nOVERALL RESULT: ALL VALIDATION CHECKS PASSED"
    )

else:

    print(
        "\nOVERALL RESULT: VALIDATION FAILED"
    )


print(
    "\nNormalization analysis completed."
)

