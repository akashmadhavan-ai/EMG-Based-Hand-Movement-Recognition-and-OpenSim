import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from pathlib import Path

# Configuration
BASE = Path(__file__).resolve().parents[1]
DATA_FILE = BASE / "datasets/raw/S1_E1_A1.mat"
OUT = BASE / "results"

FS = 2000
WINDOW = 200          # 100 ms
MOVEMENT_ID = 6
NORM_POINTS = 101

OUT.mkdir(exist_ok=True)

# Load data
data = loadmat(
    DATA_FILE,
    variable_names=["emg", "restimulus", "rerepetition"]
)

emg = data["emg"]
movement = data["restimulus"].flatten()
repetition = data["rerepetition"].flatten()

# Filter
sos = butter(
    4, [20, 450],
    btype="bandpass",
    fs=FS,
    output="sos"
)

filtered = sosfiltfilt(sos, emg, axis=0)

# Extract RMS envelopes
trials = {11: {}, 12: {}}

active = (
    (movement == MOVEMENT_ID) &
    (repetition >= 1) &
    (repetition <= 6)
)

edges = np.diff(
    np.concatenate([[0], active.astype(int), [0]])
)

starts = np.where(edges == 1)[0]
ends = np.where(edges == -1)[0]

if len(starts) != 6:
    raise ValueError("Expected six repetitions.")

for start, end in zip(starts, ends):

    rep_values = np.unique(repetition[start:end])

    if len(rep_values) != 1:
        raise ValueError("Inconsistent repetition label.")

    rep = int(rep_values[0])

    for channel in [11, 12]:

        signal = filtered[start:end, channel - 1]

        usable = (len(signal) // WINDOW) * WINDOW
        windows = signal[:usable].reshape(-1, WINDOW)

        rms = np.sqrt(np.mean(windows ** 2, axis=1))

        time = (
            np.arange(len(rms)) + 0.5
        ) * WINDOW / FS

        duration = len(signal) / FS
        normalized_time = time / duration * 100

        trials[channel][rep] = {
            "time": time,
            "rms": rms,
            "normalized_time": normalized_time
        }

# Shared-scale individual plots
for channel, name in [
    (11, "Biceps_CH11"),
    (12, "Triceps_CH12")
]:

    all_values = np.concatenate([
        trials[channel][rep]["rms"]
        for rep in range(1, 7)
    ])

    common_max = all_values.max() * 1.10

    fig, axes = plt.subplots(
        6, 1,
        figsize=(12, 13),
        sharex=True,
        sharey=True
    )

    for rep, ax in enumerate(axes, start=1):

        item = trials[channel][rep]

        ax.plot(item["time"], item["rms"])

        ax.set_title(f"Repetition {rep}")
        ax.set_ylim(0, common_max)
        ax.set_ylabel("RMS")
        ax.grid(True)

    axes[-1].set_xlabel("Time (seconds)")

    fig.suptitle(
        f"Movement 6: {name} — Shared Y-axis",
        fontsize=15
    )

    plt.tight_layout()

    plt.savefig(
        OUT / f"movement6_{name}_shared_scale.png",
        dpi=150
    )

    plt.close()

# Overlay: normalized movement time
normalized_grid = np.linspace(0, 100, NORM_POINTS)

fig, axes = plt.subplots(2, 1, figsize=(12, 9))

for ax, channel, name in [
    (axes[0], 11, "Biceps CH11"),
    (axes[1], 12, "Triceps CH12")
]:

    normalized_signals = []

    for rep in range(1, 7):

        item = trials[channel][rep]

        normalized_rms = np.interp(
            normalized_grid,
            item["normalized_time"],
            item["rms"]
        )

        normalized_signals.append(normalized_rms)

        ax.plot(
            normalized_grid,
            normalized_rms,
            alpha=0.7,
            label=f"Rep {rep}"
        )

    normalized_signals = np.array(normalized_signals)

    mean_rms = normalized_signals.mean(axis=0)

    ax.plot(
        normalized_grid,
        mean_rms,
        linewidth=2.5,
        label="Mean"
    )

    ax.set_title(name)
    ax.set_ylabel("RMS amplitude")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Normalized movement time (%)")
    ax.grid(True)
    ax.legend(ncol=4)

plt.suptitle(
    "Movement 6: Six-Repetition RMS Comparison",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    OUT / "movement6_normalized_rms_comparison.png",
    dpi=150
)

plt.close()

print("\nSTANDARDIZED COMPARISON COMPLETED")

print("\nGenerated files:")

for filename in [
    "movement6_Biceps_CH11_shared_scale.png",
    "movement6_Triceps_CH12_shared_scale.png",
    "movement6_normalized_rms_comparison.png"
]:
    print(OUT / filename)