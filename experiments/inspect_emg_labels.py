from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

file_path = Path(__file__).resolve().parents[1] / "datasets" / "raw" / "S1_E1_A1.mat"

data = loadmat(file_path)

emg = data["emg"]
stimulus = data["stimulus"].flatten()

sampling_frequency = 2000  # Provisional; verify against dataset metadata.

print("EMG CHANNEL STATISTICS")
print("=" * 50)

for channel in range(emg.shape[1]):
    signal = emg[:, channel]

    print(
        f"Channel {channel + 1:02d}: "
        f"Mean={np.mean(signal):.6e}, "
        f"Std={np.std(signal):.6e}, "
        f"Min={np.min(signal):.6e}, "
        f"Max={np.max(signal):.6e}"
    )

print("\nSTIMULUS LABEL DISTRIBUTION")
print("=" * 50)

labels, counts = np.unique(stimulus, return_counts=True)

for label, count in zip(labels, counts):
    print(
        f"Label {label:2d}: "
        f"{count:9d} samples "
        f"({count / sampling_frequency:.2f} seconds)"
    )

# Find every point where the stimulus label changes.
transitions = np.where(np.diff(stimulus) != 0)[0] + 1

print("\nFIRST 30 LABEL TRANSITIONS")
print("=" * 50)

for index in transitions[:30]:
    print(
        f"Time: {index / sampling_frequency:8.3f}s | "
        f"{stimulus[index - 1]} -> {stimulus[index]}"
    )

# Plot first 10 seconds of channel 1 and stimulus labels.
duration = 10
samples = duration * sampling_frequency

time = np.arange(samples) / sampling_frequency

fig, ax1 = plt.subplots(figsize=(14, 6))

ax1.plot(time, emg[:samples, 0])
ax1.set_xlabel("Time (seconds)")
ax1.set_ylabel("EMG amplitude")
ax1.set_title("EMG Channel 1 and Movement Labels")
ax1.grid(True)

ax2 = ax1.twinx()
ax2.step(
    time,
    stimulus[:samples],
    where="post",
    color="orange",
    alpha=0.7
)
ax2.set_ylabel("Stimulus label")

plt.tight_layout()

output = Path(__file__).resolve().parents[1] / "results" / "emg_stimulus_timeline.png"

plt.savefig(output, dpi=150)

print("\nPlot saved:", output)

plt.show()