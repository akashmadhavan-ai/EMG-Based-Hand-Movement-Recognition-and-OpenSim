from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat

file_path = Path(__file__).resolve().parents[1] / "datasets" / "raw" / "S1_E1_A1.mat"

data = loadmat(file_path)

stimulus = data["stimulus"].flatten()
repetition = data["repetition"].flatten()

fs = 2000

# Find every point where either label changes
changes = np.where(
    (np.diff(stimulus) != 0) |
    (np.diff(repetition) != 0)
)[0] + 1

starts = np.r_[0, changes]
ends = np.r_[changes, len(stimulus)]

segments = []

for start, end in zip(starts, ends):
    label = int(stimulus[start])
    rep = int(repetition[start])

    if label == 0:
        continue

    segments.append({
        "movement": label,
        "repetition": rep,
        "start_sample": start,
        "end_sample": end,
        "samples": end - start,
        "duration_seconds": (end - start) / fs
    })

df = pd.DataFrame(segments)

print("\nTRIAL SEGMENT VALIDATION")
print("=" * 60)

summary = (
    df.groupby(["movement", "repetition"])
    .agg(
        segment_count=("samples", "count"),
        total_samples=("samples", "sum"),
        duration_seconds=("duration_seconds", "sum")
    )
    .reset_index()
)

print(summary.to_string(index=False))

print("\nVALIDATION")
print("=" * 60)

print("Total continuous movement segments:", len(df))
print("Expected movement/repetition pairs:", 102)

print(
    "Pairs with multiple segments:",
    int((summary["segment_count"] > 1).sum())
)

print(
    "Pairs with missing segments:",
    102 - len(summary)
)

print("\nDuration statistics:")
print(summary["duration_seconds"].describe())

output = Path(__file__).resolve().parents[1] / "results" / "trial_segment_validation.csv"
summary.to_csv(output, index=False)

print("\nSaved:", output)