from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

file_path = Path(__file__).resolve().parents[1] / "datasets" / "raw" / "S1_E1_A1.mat"

print("Loading EMG recording...")

data = loadmat(file_path)

emg = data["emg"]
stimulus = data["stimulus"].flatten()

print("\nEMG INFORMATION")
print("-------------------------")
print("Shape:", emg.shape)
print("Channels:", emg.shape[1])
print("Samples:", emg.shape[0])
print("Data type:", emg.dtype)

print("\nSIGNAL STATISTICS")
print("-------------------------")

for channel in range(emg.shape[1]):
    signal = emg[:, channel]

    print(
        f"Channel {channel + 1:02d}: "
        f"Min={np.min(signal):.4f}, "
        f"Max={np.max(signal):.4f}, "
        f"Mean={np.mean(signal):.4f}, "
        f"Std={np.std(signal):.4f}"
    )

print("\nMOVEMENT LABELS")
print("-------------------------")
print("Unique stimulus labels:", np.unique(stimulus))

# Plot first 3 seconds.
# NinaPro DB2 nominal sampling frequency is 2,000 Hz.
sampling_frequency = 2000
duration = 3

number_of_samples = duration * sampling_frequency

time = np.arange(number_of_samples) / sampling_frequency

plt.figure(figsize=(14, 9))

for channel in range(3):
    plt.subplot(3, 1, channel + 1)

    plt.plot(
        time,
        emg[:number_of_samples, channel]
    )

    plt.title(f"EMG Channel {channel + 1}")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(True)

plt.tight_layout()

output_path = Path(__file__).resolve().parents[1] / "results" / "raw_emg_first_3_seconds.png"

plt.savefig(output_path, dpi=150)

print("\nPlot saved:", output_path)

plt.show()