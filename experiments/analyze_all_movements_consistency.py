import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from pathlib import Path

# Configuration
BASE = Path(__file__).resolve().parents[1]
DATA_FILE = BASE / "datasets/raw/S1_E1_A1.mat"
OUT = BASE / "results"

FS = 2000
WINDOW = 200
EXPECTED_TRIALS = 102

OUT.mkdir(exist_ok=True)

# Load dataset
print("Loading NinaPro dataset...")

data = loadmat(
    DATA_FILE,
    variable_names=["emg", "restimulus", "rerepetition"]
)

emg = data["emg"]
movement = data["restimulus"].flatten()
repetition = data["rerepetition"].flatten()

channels = emg.shape[1]

# Filter EMG
sos = butter(
    4,
    [20, 450],
    btype="bandpass",
    fs=FS,
    output="sos"
)

filtered = sosfiltfilt(sos, emg, axis=0)

print("Filtering completed.")
print("Channels:", channels)

# Identify continuous trials
active = movement > 0

edges = np.diff(
    np.concatenate([[0], active.astype(int), [0]])
)

starts = np.where(edges == 1)[0]
ends = np.where(edges == -1)[0]

if len(starts) != EXPECTED_TRIALS:
    raise ValueError("Expected 102 trials.")

# Extract features
records = []

for start, end in zip(starts, ends):

    movement_values = np.unique(movement[start:end])
    repetition_values = np.unique(repetition[start:end])

    if len(movement_values) != 1:
        raise ValueError("Inconsistent movement label.")

    if len(repetition_values) != 1:
        raise ValueError("Inconsistent repetition label.")

    movement_id = int(movement_values[0])
    repetition_id = int(repetition_values[0])

    duration = (end - start) / FS

    for channel in range(channels):

        signal = filtered[start:end, channel]

        usable = (len(signal) // WINDOW) * WINDOW

        windows = signal[:usable].reshape(-1, WINDOW)

        rms_values = np.sqrt(
            np.mean(windows ** 2, axis=1)
        )

        mean_rms = np.mean(rms_values)
        mean_mav = np.mean(np.abs(signal))

        peak_index = np.argmax(rms_values)

        peak_rms = rms_values[peak_index]

        peak_time = (
            (peak_index + 0.5) * WINDOW / FS
        )

        records.append({
            "movement": movement_id,
            "repetition": repetition_id,
            "channel": channel + 1,
            "duration_seconds": duration,
            "mean_RMS": mean_rms,
            "mean_MAV": mean_mav,
            "peak_RMS": peak_rms,
            "peak_time_seconds": peak_time,
            "peak_time_percent": peak_time / duration * 100
        })

trial_df = pd.DataFrame(records)

# Validate trial-level features
assert len(trial_df) == 17 * 6 * 12

assert trial_df.duplicated(
    ["movement", "repetition", "channel"]
).sum() == 0

# Save trial features
trial_file = OUT / "all_movements_trial_features.csv"

trial_df.to_csv(trial_file, index=False)

# Calculate repetition statistics
summary = (
    trial_df.groupby(["movement", "channel"])
    .agg(
        mean_RMS=("mean_RMS", "mean"),
        std_RMS=("mean_RMS", "std"),
        mean_MAV=("mean_MAV", "mean"),
        std_MAV=("mean_MAV", "std"),
        mean_peak_RMS=("peak_RMS", "mean"),
        mean_peak_time_percent=("peak_time_percent", "mean"),
        repetitions=("repetition", "count")
    )
    .reset_index()
)

summary["CV_percent"] = (
    summary["std_RMS"] / summary["mean_RMS"] * 100
)

summary_file = OUT / "all_movements_consistency_summary.csv"

summary.to_csv(summary_file, index=False)

# Create heatmaps
for column, title, filename in [
    ("mean_RMS", "Mean RMS Across Movements", "all_movements_rms_heatmap.png"),
    ("CV_percent", "Repetition Variability (CV %)", "all_movements_cv_heatmap.png")
]:

    matrix = summary.pivot(
        index="movement",
        columns="channel",
        values=column
    )

    plt.figure(figsize=(14, 8))

    plt.imshow(
        matrix.values,
        aspect="auto",
        cmap="viridis"
    )

    plt.colorbar(label=column)

    plt.xticks(
        range(channels),
        [f"CH{i}" for i in range(1, channels + 1)]
    )

    plt.yticks(
        range(17),
        [f"Movement {i}" for i in range(1, 18)]
    )

    plt.xlabel("EMG Channels")
    plt.ylabel("Movement")
    plt.title(title)

    plt.tight_layout()

    plt.savefig(OUT / filename, dpi=150)
    plt.close()

# Final report
print("\nALL MOVEMENT ANALYSIS")
print("=" * 60)

print("Trials:", len(starts))
print("Feature records:", len(trial_df))
print("Summary records:", len(summary))

print("\nRepetition counts:")
print(summary["repetitions"].value_counts().sort_index())

print("\nAverage CV by channel:")
print(
    summary.groupby("channel")["CV_percent"]
    .mean()
    .round(2)
)

print("\nHighest mean RMS movement per channel:")

for channel in range(1, channels + 1):

    subset = summary[summary["channel"] == channel]

    highest = subset.loc[subset["mean_RMS"].idxmax()]

    print(
        f"CH{channel:02d}: "
        f"Movement {int(highest['movement'])}, "
        f"RMS={highest['mean_RMS']:.6e}"
    )

print("\nGenerated files:")
print(trial_file)
print(summary_file)
print(OUT / "all_movements_rms_heatmap.png")
print(OUT / "all_movements_cv_heatmap.png")

print("\nANALYSIS COMPLETED.")