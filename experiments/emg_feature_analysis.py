from pathlib import Path
import numpy as np
import pandas as pd

from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

file_path = Path(__file__).resolve().parents[1] / "datasets" / "raw" / "S1_E1_A1.mat"

data = loadmat(file_path)

emg = data["emg"]
stimulus = data["stimulus"].flatten()

fs = 2000
channel = 0

# Band-pass filtering
sos = butter(
    4,
    [20, 450],
    btype="bandpass",
    fs=fs,
    output="sos"
)

filtered = sosfiltfilt(sos, emg[:, channel])

# Calculate features for each stimulus label
results = []

for label in np.unique(stimulus):

    signal = filtered[stimulus == label]

    rms = np.sqrt(np.mean(signal ** 2))
    mav = np.mean(np.abs(signal))

    results.append({
        "stimulus": int(label),
        "samples": len(signal),
        "duration_seconds": len(signal) / fs,
        "RMS": rms,
        "MAV": mav
    })

df = pd.DataFrame(results)

output = Path(__file__).resolve().parents[1] / "results" / "emg_features_by_stimulus.csv"

df.to_csv(output, index=False)

print("\nEMG FEATURE ANALYSIS")
print("=" * 60)
print(df.to_string(index=False))

print("\nSaved:", output)