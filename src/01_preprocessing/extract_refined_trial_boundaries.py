import numpy as np
import pandas as pd

from scipy.io import loadmat
from pathlib import Path

# Configuration
DATA_FILE = Path(__file__).resolve().parents[2] / "datasets" / "raw" / "S1_E1_A1.mat"

OUTPUT_FILE = Path(__file__).resolve().parents[2] / "results" / "refined_trial_boundaries.csv"

FS = 2000

# Load refined labels
data = loadmat(
    DATA_FILE,
    variable_names=["restimulus", "rerepetition"],
    squeeze_me=True
)

movement = np.asarray(data["restimulus"])
repetition = np.asarray(data["rerepetition"])

# Identify movement samples
active = movement > 0

# Find continuous movement intervals
edges = np.diff(
    np.concatenate(([0], active.astype(int), [0]))
)

starts = np.where(edges == 1)[0]
ends = np.where(edges == -1)[0]

trials = []

for start, end in zip(starts, ends):

    movement_segment = movement[start:end]
    repetition_segment = repetition[start:end]

    movement_labels, movement_counts = np.unique(
        movement_segment,
        return_counts=True
    )

    repetition_labels, repetition_counts = np.unique(
        repetition_segment,
        return_counts=True
    )

    movement_id = movement_labels[
        np.argmax(movement_counts)
    ]

    repetition_id = repetition_labels[
        np.argmax(repetition_counts)
    ]

    trials.append({
        "movement": int(movement_id),
        "repetition": int(repetition_id),
        "start_sample": int(start),
        "end_sample": int(end),
        "start_time": start / FS,
        "end_time": end / FS,
        "duration_seconds": (end - start) / FS,
        "movement_label_consistent": (
            len(movement_labels) == 1
        ),
        "repetition_label_consistent": (
            len(repetition_labels) == 1
        )
    })

# Create DataFrame
df = pd.DataFrame(trials)

df = df.sort_values(
    ["movement", "repetition"]
).reset_index(drop=True)

# Save
OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(OUTPUT_FILE, index=False)

# Report
print("\nREFINED TRIAL EXTRACTION")
print("------------------------")

print(f"Total trials: {len(df)}")
print(f"Expected trials: 102")

print("\nDuration statistics:")
print(df["duration_seconds"].describe())

print("\nMovement counts:")
print(df.groupby("movement").size())

print("\nConsistency checks:")
print(
    "Inconsistent movement labels:",
    (~df["movement_label_consistent"]).sum()
)

print(
    "Inconsistent repetition labels:",
    (~df["repetition_label_consistent"]).sum()
)

print("\nDuplicate movement-repetition pairs:")
print(
    df.duplicated(
        subset=["movement", "repetition"]
    ).sum()
)

print(f"\nSaved: {OUTPUT_FILE}")