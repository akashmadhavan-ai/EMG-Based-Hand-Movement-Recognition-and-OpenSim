from pathlib import Path
import numpy as np
import pandas as pd

from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

file_path = Path(__file__).resolve().parents[1] / "datasets" / "raw" / "S1_E1_A1.mat"

data = loadmat(file_path)

emg = data["emg"]
stimulus = data["stimulus"].flatten()
repetition = data["repetition"].flatten()

fs = 2000
channel = 0

# Filter EMG
sos = butter(
    4,
    [20, 450],
    btype="bandpass",
    fs=fs,
    output="sos"
)

filtered = sosfiltfilt(sos, emg[:, channel])

results = []

# Analyse each movement and repetition
for movement in range(1, 18):

    for rep in range(1, 7):

        mask = (
            (stimulus == movement) &
            (repetition == rep)
        )

        signal = filtered[mask]

        if len(signal) == 0:
            continue

        rms = np.sqrt(np.mean(signal ** 2))
        mav = np.mean(np.abs(signal))

        results.append({
            "movement": movement,
            "repetition": rep,
            "samples": len(signal),
            "duration_seconds": len(signal) / fs,
            "RMS": rms,
            "MAV": mav
        })

df = pd.DataFrame(results)

output = Path(__file__).resolve().parents[1] / "results" / "emg_trial_features.csv"

df.to_csv(output, index=False)

print("\nTRIAL-LEVEL EMG FEATURES")
print("=" * 65)
print(df.to_string(index=False))

# Calculate movement-level statistics
summary = (
    df.groupby("movement")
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
    Path(__file__).resolve().parents[1] / "results" / "emg_movement_summary.csv"
)

summary.to_csv(summary_output, index=False)

print("\nMOVEMENT SUMMARY")
print("=" * 65)
print(summary.to_string(index=False))

print("\nSaved:")
print(output)
print(summary_output)