from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

CSV_DIR = PROJECT_DIR / "results" / "CSV"
PNG_DIR = PROJECT_DIR / "results" / "PNG"

INPUT_FILE = CSV_DIR / "normalized_emg_subject_movement_summary.csv"

OUTPUT_CSV = CSV_DIR / "subject_wise_movement_profiles.csv"
SUMMARY_CSV = CSV_DIR / "subject_movement_profile_summary.csv"

SUBJECTS = ["S1", "S2", "S3", "S4", "S5"]
MOVEMENTS = list(range(1, 18))
CHANNELS = list(range(1, 13))
FEATURES = ["RMS", "MAV"]

CSV_DIR.mkdir(parents=True, exist_ok=True)
PNG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD AND VALIDATE INPUT
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "subject", "movement", "channel", "RMS", "MAV"
]

if not set(required_columns).issubset(df.columns):
    raise ValueError("Required columns are missing.")

if len(df) != 1020:
    raise ValueError(f"Expected 1020 input records, got {len(df)}.")

if df.duplicated(["subject", "movement", "channel"]).any():
    raise ValueError("Duplicate input records detected.")

if df[FEATURES].isna().any().any():
    raise ValueError("Missing input feature values.")

if not np.isfinite(df[FEATURES].to_numpy()).all():
    raise ValueError("Non-finite input values detected.")

if set(df["subject"]) != set(SUBJECTS):
    raise ValueError("Unexpected subjects.")

if set(df["movement"]) != set(MOVEMENTS):
    raise ValueError("Unexpected movements.")

if set(df["channel"]) != set(CHANNELS):
    raise ValueError("Unexpected channels.")

if (df[FEATURES] < 0).any().any():
    raise ValueError("Negative feature values detected.")

print("SUBJECT-WISE MOVEMENT PROFILE ANALYSIS")
print("=" * 55)
print(f"Input records: {len(df)}")
print("[PASS] Input validation")


# ============================================================
# 3. CALCULATE WITHIN-SUBJECT PROFILES
# ============================================================

profile_frames = []

for feature in FEATURES:

    for subject in SUBJECTS:

        for channel in CHANNELS:

            subset = df[
                (df["subject"] == subject)
                & (df["channel"] == channel)
            ].sort_values("movement")

            values = subset[feature].to_numpy()

            minimum = values.min()
            maximum = values.max()

            if maximum == minimum:
                normalized = np.zeros_like(values)
            else:
                normalized = (
                    (values - minimum)
                    / (maximum - minimum)
                )

            profile_frames.append(
                pd.DataFrame({
                    "subject": subset["subject"].to_numpy(),
                    "movement": subset["movement"].to_numpy(),
                    "channel": subset["channel"].to_numpy(),
                    "feature": feature,
                    "feature_value": values,
                    "within_subject_minmax": normalized
                })
            )

profiles = pd.concat(profile_frames, ignore_index=True)


# ============================================================
# 4. SAVE PROFILE DATA
# ============================================================

profiles.to_csv(OUTPUT_CSV, index=False)

print(f"[PASS] Profile data saved: {OUTPUT_CSV}")


# ============================================================
# 5. SUBJECT-LEVEL SUMMARY
# ============================================================

summary = (
    profiles
    .groupby(["feature", "subject"])["within_subject_minmax"]
    .agg(
        mean_profile="mean",
        std_profile="std",
        minimum_profile="min",
        maximum_profile="max",
        records="count"
    )
    .reset_index()
)

summary.to_csv(SUMMARY_CSV, index=False)

print(f"[PASS] Summary saved: {SUMMARY_CSV}")


# ============================================================
# 6. GENERATE HEATMAPS
# ============================================================

for feature in FEATURES:

    feature_data = profiles[
        profiles["feature"] == feature
    ]

    for subject in SUBJECTS:

        subject_data = feature_data[
            feature_data["subject"] == subject
        ]

        matrix = subject_data.pivot(
            index="channel",
            columns="movement",
            values="within_subject_minmax"
        ).reindex(
            index=CHANNELS,
            columns=MOVEMENTS
        )

        fig, ax = plt.subplots(figsize=(13, 6))

        image = ax.imshow(
            matrix.to_numpy(),
            aspect="auto",
            interpolation="nearest",
            vmin=0,
            vmax=1
        )

        ax.set_title(f"{subject} - {feature} Movement Profile")
        ax.set_xlabel("Movement")
        ax.set_ylabel("EMG Channel")

        ax.set_xticks(range(17))
        ax.set_xticklabels(MOVEMENTS)

        ax.set_yticks(range(12))
        ax.set_yticklabels([f"CH{i}" for i in CHANNELS])

        fig.colorbar(
            image,
            ax=ax,
            label="Within-subject min-max value"
        )

        plt.tight_layout()

        output_image = (
            PNG_DIR / f"{subject}_{feature}_movement_profile.png"
        )

        plt.savefig(output_image, dpi=200)
        plt.close(fig)

        print(f"[PASS] Generated: {output_image.name}")


# ============================================================
# 7. FINAL VALIDATION
# ============================================================

checks = {

    "Expected 2040 profile records":
        len(profiles) == 2040,

    "Five subjects present":
        profiles["subject"].nunique() == 5,

    "Seventeen movements present":
        profiles["movement"].nunique() == 17,

    "Twelve channels present":
        profiles["channel"].nunique() == 12,

    "Both features present":
        set(profiles["feature"].unique()) == set(FEATURES),

    "No duplicate records":
        not profiles.duplicated(
            ["subject", "movement", "channel", "feature"]
        ).any(),

    "Normalized values between 0 and 1":
        profiles["within_subject_minmax"].between(0, 1).all(),

    "No missing values":
        profiles.notna().all().all(),

    "Expected 10 heatmaps":
        all(
            (
                PNG_DIR / f"{subject}_{feature}_movement_profile.png"
            ).exists()
            for subject in SUBJECTS
            for feature in FEATURES
        )
}


print("\n========== VALIDATION ==========")

for name, passed in checks.items():
    print(f"[{'PASS' if passed else 'FAIL'}] {name}")


# ============================================================
# 8. FINAL SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")
print(summary.to_string(index=False))

print("\nOutput files:")
print(OUTPUT_CSV)
print(SUMMARY_CSV)
print(PNG_DIR)

if all(checks.values()):
    print("\nOVERALL RESULT: ALL CHECKS PASSED")
else:
    print("\nOVERALL RESULT: VALIDATION FAILED")