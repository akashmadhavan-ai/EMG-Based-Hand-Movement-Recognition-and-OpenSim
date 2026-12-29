import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "results"

original = pd.read_csv(
    BASE / "emg_12channel_trial_features.csv"
)

refined = pd.read_csv(
    BASE / "emg_12channel_refined_trial_features.csv"
)

# Match identical movement, repetition and channel
merged = original.merge(
    refined,
    on=["movement", "repetition", "channel"],
    suffixes=("_original", "_refined")
)

# Calculate relative RMS difference
merged["RMS_change_percent"] = (
    (merged["RMS_refined"] - merged["RMS_original"])
    / merged["RMS_original"].replace(0, np.nan)
) * 100

# Calculate repetition variability
def calculate_cv(values):
    mean = values.mean()

    if mean == 0:
        return np.nan

    return (values.std() / mean) * 100


consistency = (
    merged.groupby(["movement", "channel"])
    .agg(
        original_mean=("RMS_original", "mean"),
        refined_mean=("RMS_refined", "mean"),
        original_std=("RMS_original", "std"),
        refined_std=("RMS_refined", "std"),
        mean_RMS_change=("RMS_change_percent", "mean"),
        original_CV=("RMS_original", calculate_cv),
        refined_CV=("RMS_refined", calculate_cv),
        repetitions=("repetition", "count")
    )
    .reset_index()
)

output = BASE / "refined_repetition_consistency.csv"

consistency.to_csv(output, index=False)

print("\nREPETITION CONSISTENCY ANALYSIS")
print("=" * 60)

print("Matched records:", len(merged))
print("Expected records:", 1224)

print("\nBICEPS AND TRICEPS")
print("=" * 60)

print(
    consistency[
        consistency["channel"].isin([11, 12])
    ][
        [
            "movement",
            "channel",
            "original_CV",
            "refined_CV",
            "mean_RMS_change"
        ]
    ].round(2).to_string(index=False)
)

print("\nOVERALL CV COMPARISON")
print("=" * 60)

print(
    "Original average CV:",
    consistency["original_CV"].mean()
)

print(
    "Refined average CV:",
    consistency["refined_CV"].mean()
)

print("\nSaved:", output)