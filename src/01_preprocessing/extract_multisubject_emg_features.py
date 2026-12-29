from pathlib import Path

import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
CSV_DIR = RESULTS_DIR / "CSV"
NPY_DIR = RESULTS_DIR / "NPY"
CSV_DIR.mkdir(parents=True, exist_ok=True)
NPY_DIR.mkdir(parents=True, exist_ok=True)

BOUNDARY_FILE = CSV_DIR / "multisubject_trial_boundaries.csv"

FS = 2000
EXPECTED_SUBJECTS = 5
EXPECTED_MOVEMENTS = 17
EXPECTED_REPETITIONS = 6
EXPECTED_CHANNELS = 12

all_features = []

print("Starting multi-subject EMG feature extraction...")

# Load validated trial boundaries
boundaries = pd.read_csv(BOUNDARY_FILE)

for subject_id in range(1, 6):

    subject = f"S{subject_id}"

    print(f"\nProcessing {subject}")

    filtered_file = NPY_DIR / f"{subject}_E1_filtered.npy"

    if not filtered_file.exists():
        raise FileNotFoundError(filtered_file)

    # Load one subject at a time
    emg = np.load(filtered_file, mmap_mode="r")

    subject_boundaries = boundaries[
        boundaries["subject"] == subject
    ]

    if len(subject_boundaries) != 102:
        raise ValueError(
            f"{subject}: Expected 102 trials, "
            f"found {len(subject_boundaries)}"
        )

    subject_records = []

    for _, trial in subject_boundaries.iterrows():

        start = int(trial["start_sample"])
        end = int(trial["end_sample"])

        movement = int(trial["movement"])
        repetition = int(trial["repetition"])

        if start < 0 or end > emg.shape[0] or start >= end:
            raise ValueError(
                f"{subject}: Invalid trial boundaries "
                f"for movement {movement}, repetition {repetition}"
            )

        # Extract trial: samples x 12 channels
        signal = emg[start:end, :]

        # Full-trial RMS and MAV
        rms = np.sqrt(np.mean(signal ** 2, axis=0))
        mav = np.mean(np.abs(signal), axis=0)

        duration = (end - start) / FS

        for channel in range(EXPECTED_CHANNELS):

            subject_records.append({

                "subject": subject,
                "movement": movement,
                "repetition": repetition,
                "channel": channel + 1,

                "start_sample": start,
                "end_sample": end,
                "duration_seconds": duration,

                "RMS": float(rms[channel]),
                "MAV": float(mav[channel])
            })

    all_features.extend(subject_records)

    print(f"Trials processed: {len(subject_boundaries)}")
    print(f"Feature records: {len(subject_records)}")

    del emg

# Create feature DataFrame
features_df = pd.DataFrame(all_features)

# Save complete feature dataset
feature_file = CSV_DIR / "multisubject_emg_trial_features.csv"

features_df.to_csv(feature_file, index=False)

# Generate subject-wise movement/channel summaries
summary_df = (
    features_df
    .groupby(["subject", "movement", "channel"])
    .agg(
        repetition_count=("repetition", "nunique"),
        mean_RMS=("RMS", "mean"),
        std_RMS=("RMS", "std"),
        mean_MAV=("MAV", "mean"),
        std_MAV=("MAV", "std")
    )
    .reset_index()
)

summary_df["CV_RMS_percent"] = (
    summary_df["std_RMS"] /
    summary_df["mean_RMS"].replace(0, np.nan)
) * 100

summary_df["CV_MAV_percent"] = (
    summary_df["std_MAV"] /
    summary_df["mean_MAV"].replace(0, np.nan)
) * 100

summary_file = CSV_DIR / "multisubject_emg_feature_summary.csv"

summary_df.to_csv(summary_file, index=False)

# Validation
expected_records = (
    EXPECTED_SUBJECTS
    * EXPECTED_MOVEMENTS
    * EXPECTED_REPETITIONS
    * EXPECTED_CHANNELS
)

expected_summary_records = (
    EXPECTED_SUBJECTS
    * EXPECTED_MOVEMENTS
    * EXPECTED_CHANNELS
)

checks = {
    "Expected feature record count":
        len(features_df) == expected_records,

    "Expected summary record count":
        len(summary_df) == expected_summary_records,

    "No duplicate subject/movement/repetition/channel":
        not features_df.duplicated(
            ["subject", "movement", "repetition", "channel"]
        ).any(),

    "All subjects present":
        features_df["subject"].nunique() == EXPECTED_SUBJECTS,

    "All movements present":
        features_df["movement"].nunique() == EXPECTED_MOVEMENTS,

    "All repetitions present":
        features_df["repetition"].nunique() == EXPECTED_REPETITIONS,

    "All channels present":
        features_df["channel"].nunique() == EXPECTED_CHANNELS,

    "Six repetitions in every summary group":
        (summary_df["repetition_count"] == 6).all(),

    "No missing RMS or MAV":
        features_df[["RMS", "MAV"]].notna().all().all(),

    "All feature values finite and nonnegative":
        np.isfinite(features_df[["RMS", "MAV"]].to_numpy()).all()
        and (features_df[["RMS", "MAV"]] >= 0).all().all()
}

print("\n========== VALIDATION RESULTS ==========")

for name, passed in checks.items():
    print(f"[{'PASS' if passed else 'FAIL'}] {name}")

print("\n========== FINAL SUMMARY ==========")

print(f"Total feature records: {len(features_df)}")
print(f"Total summary records: {len(summary_df)}")

print("\nSubject-wise feature counts:")

print(
    features_df.groupby("subject").size().to_string()
)

print(f"\nFeature dataset: {feature_file}")
print(f"Feature summary: {summary_file}")

if all(checks.values()):
    print("\nOVERALL RESULT: ALL VALIDATION CHECKS PASSED")
else:
    print("\nOVERALL RESULT: VALIDATION FAILED")