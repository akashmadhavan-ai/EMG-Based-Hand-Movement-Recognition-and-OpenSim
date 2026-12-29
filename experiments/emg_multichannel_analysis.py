from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

file_path = Path(__file__).resolve().parents[1] / "datasets" / "raw" / "S1_E1_A1.mat"

data = loadmat(file_path)

emg = data["emg"]
stimulus = data["stimulus"].flatten()
repetition = data["repetition"].flatten()

fs = 2000
number_of_channels = emg.shape[1]

print("MULTI-CHANNEL EMG ANALYSIS")
print("=" * 60)
print("Samples:", emg.shape[0])
print("Channels:", number_of_channels)
print("Sampling frequency:", fs)

# --------------------------------------------------
# 2. FILTER ALL CHANNELS
# --------------------------------------------------

sos = butter(
    4,
    [20, 450],
    btype="bandpass",
    fs=fs,
    output="sos"
)

filtered_emg = sosfiltfilt(
    sos,
    emg,
    axis=0
)

print("\nFiltering completed.")

# --------------------------------------------------
# 3. CALCULATE RESTING BASELINE
# --------------------------------------------------

rest_mask = stimulus == 0

rest_rms = np.sqrt(
    np.mean(filtered_emg[rest_mask] ** 2, axis=0)
)

print("\nRESTING RMS BASELINE")
print("=" * 60)

for ch in range(number_of_channels):
    print(
        f"Channel {ch + 1:02d}: "
        f"{rest_rms[ch]:.6e}"
    )

# --------------------------------------------------
# 4. TRIAL-LEVEL FEATURE EXTRACTION
# --------------------------------------------------

results = []

for movement in range(1, 18):

    for rep in range(1, 7):

        mask = (
            (stimulus == movement) &
            (repetition == rep)
        )

        trial_data = filtered_emg[mask]

        if len(trial_data) == 0:
            continue

        for ch in range(number_of_channels):

            signal = trial_data[:, ch]

            rms = np.sqrt(np.mean(signal ** 2))
            mav = np.mean(np.abs(signal))

            results.append({
                "movement": movement,
                "repetition": rep,
                "channel": ch + 1,
                "samples": len(signal),
                "RMS": rms,
                "MAV": mav
            })

trial_df = pd.DataFrame(results)

trial_output = (
    Path(__file__).resolve().parents[1] / "results" / "emg_12channel_trial_features.csv"
)

trial_df.to_csv(trial_output, index=False)

# --------------------------------------------------
# 5. MOVEMENT-LEVEL SUMMARY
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
    Path(__file__).resolve().parents[1] / "results" / "emg_12channel_summary.csv"
)

summary.to_csv(summary_output, index=False)

# --------------------------------------------------
# 6. CREATE RMS MATRICES
# --------------------------------------------------

rms_matrix = summary.pivot(
    index="movement",
    columns="channel",
    values="mean_RMS"
)

# Compare movement RMS with resting RMS.
# This is a ratio, not a calibrated activation level.

ratio_matrix = rms_matrix.copy()

for ch in range(1, number_of_channels + 1):
    baseline = rest_rms[ch - 1]

    ratio_matrix[ch] = (
        rms_matrix[ch] / baseline
        if baseline > 0 else np.nan
    )

# --------------------------------------------------
# 7. RAW RMS HEATMAP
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

plt.title("12-Channel EMG Mean RMS Heatmap")
plt.xlabel("EMG Channels")
plt.ylabel("Movement Classes")

plt.tight_layout()

rms_plot = (
    Path(__file__).resolve().parents[1] / "results" / "emg_12channel_rms_heatmap.png"
)

plt.savefig(rms_plot, dpi=150)
plt.close()

# --------------------------------------------------
# 8. REST-NORMALIZED ACTIVITY HEATMAP
# --------------------------------------------------

plt.figure(figsize=(14, 8))

plt.imshow(
    ratio_matrix.values,
    aspect="auto",
    cmap="magma"
)

plt.colorbar(label="Movement RMS / Resting RMS")

plt.xticks(
    range(number_of_channels),
    [f"CH{i}" for i in range(1, 13)]
)

plt.yticks(
    range(17),
    [f"Movement {i}" for i in range(1, 18)]
)

plt.title("EMG Activity Relative to Resting Baseline")
plt.xlabel("EMG Channels")
plt.ylabel("Movement Classes")

plt.tight_layout()

ratio_plot = (
    Path(__file__).resolve().parents[1] / "results" / "emg_12channel_rest_ratio.png"
)

plt.savefig(ratio_plot, dpi=150)
plt.close()

# --------------------------------------------------
# 9. FINAL SUMMARY
# --------------------------------------------------

print("\nANALYSIS SUMMARY")
print("=" * 60)

print("Total feature records:", len(trial_df))
print("Expected records:", 17 * 6 * 12)

print("Unique movements:", trial_df["movement"].nunique())
print("Unique repetitions:", trial_df["repetition"].nunique())
print("Unique channels:", trial_df["channel"].nunique())

print("\nHIGHEST RMS MOVEMENT PER CHANNEL")
print("=" * 60)

for ch in range(1, 13):

    channel_data = summary[
        summary["channel"] == ch
    ]

    highest = channel_data.loc[
        channel_data["mean_RMS"].idxmax()
    ]

    print(
        f"Channel {ch:02d}: "
        f"Movement {int(highest['movement'])}, "
        f"RMS={highest['mean_RMS']:.6e}"
    )

print("\nFILES GENERATED")
print("=" * 60)

print(trial_output)
print(summary_output)
print(rms_plot)
print(ratio_plot)

print("\nMULTI-CHANNEL ANALYSIS COMPLETED.")