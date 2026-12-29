import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from pathlib import Path

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = BASE_DIR / "datasets/raw/S1_E1_A1.mat"
RESULTS_DIR = BASE_DIR / "results"

FS = 2000
EXPECTED_TRIALS = 102
EXPECTED_CHANNELS = 12

RESULTS_DIR.mkdir(exist_ok=True)

print("REFINED MULTI-CHANNEL EMG ANALYSIS")
print("=" * 60)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

data = loadmat(
    DATA_FILE,
    variable_names=[
        "emg",
        "restimulus",
        "rerepetition"
    ]
)

emg = data["emg"]

movement = data["restimulus"].flatten()
repetition = data["rerepetition"].flatten()

number_of_samples, number_of_channels = emg.shape

print("Samples:", number_of_samples)
print("Channels:", number_of_channels)
print("Sampling frequency:", FS)

assert len(movement) == number_of_samples
assert len(repetition) == number_of_samples
assert number_of_channels == EXPECTED_CHANNELS

# --------------------------------------------------
# 3. FILTER EMG SIGNAL
# --------------------------------------------------

sos = butter(
    4,
    [20, 450],
    btype="bandpass",
    fs=FS,
    output="sos"
)

filtered_emg = sosfiltfilt(
    sos,
    emg,
    axis=0
)

print("\nFiltering completed.")

# --------------------------------------------------
# 4. CALCULATE RESTING BASELINE
# --------------------------------------------------

rest_mask = movement == 0

rest_data = filtered_emg[rest_mask]

rest_rms = np.sqrt(
    np.mean(rest_data ** 2, axis=0)
)

print("\nRESTING RMS BASELINE")
print("=" * 60)

for ch in range(number_of_channels):
    print(
        f"CH{ch + 1:02d}: "
        f"{rest_rms[ch]:.6e}"
    )

# --------------------------------------------------
# 5. IDENTIFY CONTINUOUS TRIALS
# --------------------------------------------------

active = movement > 0

edges = np.diff(
    np.concatenate([
        [0],
        active.astype(int),
        [0]
    ])
)

starts = np.where(edges == 1)[0]
ends = np.where(edges == -1)[0]

print("\nDetected trials:", len(starts))

assert len(starts) == EXPECTED_TRIALS
assert len(starts) == len(ends)

# --------------------------------------------------
# 6. EXTRACT TRIAL FEATURES
# --------------------------------------------------

results = []

for start, end in zip(starts, ends):

    trial_movement = movement[start:end]
    trial_repetition = repetition[start:end]

    unique_movements = np.unique(trial_movement)
    unique_repetitions = np.unique(trial_repetition)

    if len(unique_movements) != 1:
        raise ValueError(
            f"Inconsistent movement at sample {start}"
        )

    if len(unique_repetitions) != 1:
        raise ValueError(
            f"Inconsistent repetition at sample {start}"
        )

    movement_id = int(unique_movements[0])
    repetition_id = int(unique_repetitions[0])

    trial_data = filtered_emg[start:end]

    for ch in range(number_of_channels):

        signal = trial_data[:, ch]

        rms = np.sqrt(np.mean(signal ** 2))
        mav = np.mean(np.abs(signal))

        results.append({
            "movement": movement_id,
            "repetition": repetition_id,
            "channel": ch + 1,
            "start_sample": start,
            "end_sample": end,
            "duration_seconds": (end - start) / FS,
            "samples": len(signal),
            "RMS": rms,
            "MAV": mav
        })

trial_df = pd.DataFrame(results)

# --------------------------------------------------
# 7. VALIDATE TRIAL FEATURES
# --------------------------------------------------

expected_records = (
    17 * 6 * number_of_channels
)

print("\nFEATURE VALIDATION")
print("=" * 60)

print("Feature records:", len(trial_df))
print("Expected records:", expected_records)

print(
    "Unique movements:",
    trial_df["movement"].nunique()
)

print(
    "Unique repetitions:",
    trial_df["repetition"].nunique()
)

print(
    "Unique channels:",
    trial_df["channel"].nunique()
)

duplicates = trial_df.duplicated(
    subset=["movement", "repetition", "channel"]
).sum()

print("Duplicate records:", duplicates)

assert len(trial_df) == expected_records
assert duplicates == 0
assert trial_df["RMS"].notna().all()
assert trial_df["MAV"].notna().all()

# --------------------------------------------------
# 8. SAVE TRIAL FEATURES
# --------------------------------------------------

trial_output = (
    RESULTS_DIR /
    "emg_12channel_refined_trial_features.csv"
)

trial_df.to_csv(trial_output, index=False)

# --------------------------------------------------
# 9. MOVEMENT-LEVEL SUMMARY
# --------------------------------------------------

summary = (
    trial_df.groupby(["movement", "channel"])
    .agg(
        mean_RMS=("RMS", "mean"),
        std_RMS=("RMS", "std"),
        mean_MAV=("MAV", "mean"),
        std_MAV=("MAV", "std"),
        repetitions=("repetition", "count")
    )
    .reset_index()
)

summary_output = (
    RESULTS_DIR /
    "emg_12channel_refined_summary.csv"
)

summary.to_csv(summary_output, index=False)

# --------------------------------------------------
# 10. CREATE RMS MATRICES
# --------------------------------------------------

rms_matrix = summary.pivot(
    index="movement",
    columns="channel",
    values="mean_RMS"
)

ratio_matrix = rms_matrix.copy()

for ch in range(1, number_of_channels + 1):

    baseline = rest_rms[ch - 1]

    ratio_matrix[ch] = (
        rms_matrix[ch] / baseline
        if baseline > 0 else np.nan
    )

# --------------------------------------------------
# 11. RAW RMS HEATMAP
# --------------------------------------------------

plt.figure(figsize=(14, 8))

plt.imshow(
    rms_matrix.values,
    aspect="auto",
    cmap="viridis"
)

plt.colorbar(label="Mean RMS amplitude")

plt.xticks(
    range(number_of_channels),
    [f"CH{i}" for i in range(1, 13)]
)

plt.yticks(
    range(17),
    [f"Movement {i}" for i in range(1, 18)]
)

plt.title("Refined 12-Channel EMG RMS Heatmap")
plt.xlabel("EMG Channels")
plt.ylabel("Movement Classes")

plt.tight_layout()

rms_plot = (
    RESULTS_DIR /
    "emg_12channel_refined_rms_heatmap.png"
)

plt.savefig(rms_plot, dpi=150)
plt.close()

# --------------------------------------------------
# 12. REST-NORMALIZED HEATMAP
# --------------------------------------------------

plt.figure(figsize=(14, 8))

plt.imshow(
    ratio_matrix.values,
    aspect="auto",
    cmap="magma"
)

plt.colorbar(
    label="Movement RMS / Resting RMS"
)

plt.xticks(
    range(number_of_channels),
    [f"CH{i}" for i in range(1, 13)]
)

plt.yticks(
    range(17),
    [f"Movement {i}" for i in range(1, 18)]
)

plt.title("Refined EMG Activity Relative to Rest")
plt.xlabel("EMG Channels")
plt.ylabel("Movement Classes")

plt.tight_layout()

ratio_plot = (
    RESULTS_DIR /
    "emg_12channel_refined_rest_ratio.png"
)

plt.savefig(ratio_plot, dpi=150)
plt.close()

# --------------------------------------------------
# 13. FINAL REPORT
# --------------------------------------------------

print("\nFINAL ANALYSIS SUMMARY")
print("=" * 60)

print("Total trials:", len(starts))
print("Total feature records:", len(trial_df))
print("Summary records:", len(summary))

print("\nTRIAL DURATION")
print(trial_df.groupby(
    ["movement", "repetition"]
)["duration_seconds"].first().describe())

print("\nHIGHEST RMS MOVEMENT PER CHANNEL")
print("=" * 60)

for ch in range(1, number_of_channels + 1):

    channel_data = summary[
        summary["channel"] == ch
    ]

    highest = channel_data.loc[
        channel_data["mean_RMS"].idxmax()
    ]

    print(
        f"CH{ch:02d}: "
        f"Movement {int(highest['movement'])}, "
        f"RMS={highest['mean_RMS']:.6e}"
    )

print("\nGENERATED FILES")
print("=" * 60)

print(trial_output)
print(summary_output)
print(rms_plot)
print(ratio_plot)

print("\nREFINED EMG ANALYSIS COMPLETED.")