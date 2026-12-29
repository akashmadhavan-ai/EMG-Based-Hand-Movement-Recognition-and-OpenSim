import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "results"

original = pd.read_csv(
    BASE / "emg_12channel_summary.csv"
)

refined = pd.read_csv(
    BASE / "emg_12channel_refined_summary.csv"
)

comparison = original.merge(
    refined,
    on=["movement", "channel"],
    suffixes=("_original", "_refined")
)

comparison["RMS_difference"] = (
    comparison["mean_RMS_refined"]
    - comparison["mean_RMS_original"]
)

comparison["RMS_change_percent"] = (
    comparison["RMS_difference"]
    / comparison["mean_RMS_original"]
    * 100
)

print("\nORIGINAL VS REFINED EMG COMPARISON")
print("=" * 60)

print("Total comparisons:", len(comparison))

print("\nLargest RMS changes:")
print(
    comparison.assign(
        absolute_change=comparison["RMS_change_percent"].abs()
    )
    .sort_values("absolute_change", ascending=False)
    [["movement", "channel",
      "mean_RMS_original", "mean_RMS_refined",
      "RMS_change_percent"]]
    .head(15)
    .to_string(index=False)
)

print("\nBICEPS AND TRICEPS COMPARISON")
print("=" * 60)

print(
    comparison[
        comparison["channel"].isin([11, 12])
    ][
        ["movement", "channel",
         "mean_RMS_original", "mean_RMS_refined",
         "RMS_change_percent"]
    ].to_string(index=False)
)

output = BASE / "original_vs_refined_feature_comparison.csv"

comparison.to_csv(output, index=False)

print("\nSaved:", output)