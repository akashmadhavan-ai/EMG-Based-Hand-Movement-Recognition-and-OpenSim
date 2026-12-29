from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

file_path = Path(__file__).resolve().parents[1] / "datasets" / "raw" / "S1_E1_A1.mat"

data = loadmat(file_path)

emg = data["emg"]
stimulus = data["stimulus"].flatten()

fs = 2000
channel = 0

# Select first 10 seconds
duration = 10
samples = duration * fs

raw_signal = emg[:samples, channel]
labels = stimulus[:samples]

# Design band-pass filter
low_cutoff = 20
high_cutoff = 450

sos = butter(
    4,
    [low_cutoff, high_cutoff],
    btype="bandpass",
    fs=fs,
    output="sos"
)

filtered_signal = sosfiltfilt(sos, raw_signal)

# Full-wave rectification
rectified_signal = np.abs(filtered_signal)

# RMS using a 100 ms moving window
window_size = int(0.1 * fs)

kernel = np.ones(window_size) / window_size

rms_signal = np.sqrt(
    np.convolve(filtered_signal**2, kernel, mode="same")
)

time = np.arange(samples) / fs

# Plot
fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)

axes[0].plot(time, raw_signal)
axes[0].set_title("Raw EMG")

axes[1].plot(time, filtered_signal)
axes[1].set_title("Filtered EMG (20–450 Hz)")

axes[2].plot(time, rectified_signal)
axes[2].set_title("Rectified EMG")

axes[3].plot(time, rms_signal)
axes[3].set_title("RMS Envelope (100 ms window)")

for ax in axes:
    ax.grid(True)
    ax.set_ylabel("Amplitude")

axes[3].set_xlabel("Time (seconds)")

plt.tight_layout()

output = Path(__file__).resolve().parents[1] / "results" / "emg_filtering_pipeline.png"

plt.savefig(output, dpi=150)

print("Saved:", output)
print("Channel:", channel + 1)
print("Sampling frequency:", fs)
print("Filter:", low_cutoff, "-", high_cutoff, "Hz")

plt.show()