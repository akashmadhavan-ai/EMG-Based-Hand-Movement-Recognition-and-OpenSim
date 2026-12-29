import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

from pathlib import Path

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE = Path(__file__).resolve().parents[1]

DATA_FILE = BASE / "datasets/raw/S1_E1_A1.mat"
OUTPUT_DIR = BASE / "results"

FS = 2000
MOVEMENT_ID = 6
CHANNELS = {
    "Biceps CH11": 10,
    "Triceps CH12": 11
}

WINDOW_MS = 100
WINDOW_SAMPLES = int(FS * WINDOW_MS / 1000)

OUTPUT_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading NinaPro dataset...")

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

print("EMG shape:", emg.shape)

# --------------------------------------------------
# FILTER SIGNAL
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

print("Filtering completed.")

# --------------------------------------------------
# IDENTIFY SIX CONTINUOUS TRIALS
# --------------------------------------------------

active = (
    (movement == MOVEMENT_ID) &
    (repetition >= 1) &
    (repetition <= 6)
)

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

if len(starts) != 6:
    raise ValueError(
        f"Expected 6 trials, found {len(starts)}"
    )

# --------------------------------------------------
# EXTRACT TRIAL SIGNALS
# --------------------------------------------------

trial_signals = []

for start, end in zip(starts, ends):

    trial_movement = np.unique(movement[start:end])
    trial_repetition = np.unique(repetition[start:end])

    if (
        len(trial_movement) != 1
        or len(trial_repetition) != 1
    ):
        raise ValueError("Inconsistent trial labels.")

    rep = int(trial_repetition[0])

    signals = {}

    for name, channel_index in CHANNELS.items():

        signal = filtered_emg[
            start:end,
            channel_index
        ]

        signals[name] = signal

    trial_signals.append({
        "repetition": rep,
        "duration": (end - start) / FS,
        "signals": signals
    })

print("All six trials extracted.")

# --------------------------------------------------
# PLOT 1: FILTERED EMG
# --------------------------------------------------

fig, axes = plt.subplots(
    6,
    2,
    figsize=(16, 15)
)

for row, trial in enumerate(trial_signals):

    rep = trial["repetition"]

    for col, channel_name in enumerate(CHANNELS):

        signal = trial["signals"][channel_name]

        time = np.arange(len(signal)) / FS

        axes[row, col].plot(time, signal)

        axes[row, col].set_title(
            f"{channel_name} | Repetition {rep}"
        )

        axes[row, col].set_ylabel("Amplitude")
        axes[row, col].grid(True)

        if row == 5:
            axes[row, col].set_xlabel("Time (seconds)")

fig.suptitle(
    "Movement 6: Filtered EMG — Biceps vs Triceps",
    fontsize=16
)

plt.tight_layout()

filtered_plot = (
    OUTPUT_DIR /
    "movement6_biceps_triceps_filtered.png"
)

plt.savefig(filtered_plot, dpi=150)
plt.close()

# --------------------------------------------------
# PLOT 2: RMS ENVELOPE
# --------------------------------------------------

fig, axes = plt.subplots(
    6,
    2,
    figsize=(16, 15)
)

for row, trial in enumerate(trial_signals):

    rep = trial["repetition"]

    for col, channel_name in enumerate(CHANNELS):

        signal = trial["signals"][channel_name]

        # Rectify and calculate non-overlapping RMS
        usable_length = (
            len(signal) // WINDOW_SAMPLES
        ) * WINDOW_SAMPLES

        trimmed = signal[:usable_length]

        windows = trimmed.reshape(
            -1,
            WINDOW_SAMPLES
        )

        rms = np.sqrt(
            np.mean(windows ** 2, axis=1)
        )

        time = (
            np.arange(len(rms)) + 0.5
        ) * WINDOW_MS / 1000

        axes[row, col].plot(time, rms)

        axes[row, col].set_title(
            f"{channel_name} | Repetition {rep}"
        )

        axes[row, col].set_ylabel("RMS amplitude")
        axes[row, col].grid(True)

        if row == 5:
            axes[row, col].set_xlabel("Time (seconds)")

fig.suptitle(
    "Movement 6: 100 ms RMS Envelope — Biceps vs Triceps",
    fontsize=16
)

plt.tight_layout()

rms_plot = (
    OUTPUT_DIR /
    "movement6_biceps_triceps_rms.png"
)

plt.savefig(rms_plot, dpi=150)
plt.close()

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\nMOVEMENT 6 SUMMARY")
print("=" * 50)

for trial in trial_signals:

    print(
        f"\nRepetition {trial['repetition']}: "
        f"{trial['duration']:.3f} seconds"
    )

    for channel_name, signal in trial["signals"].items():

        rms = np.sqrt(np.mean(signal ** 2))
        mav = np.mean(np.abs(signal))

        print(
            f"{channel_name}: "
            f"RMS={rms:.6e}, "
            f"MAV={mav:.6e}"
        )

print("\nGENERATED PLOTS")
print(filtered_plot)
print(rms_plot)

print("\nMOVEMENT 6 ANALYSIS COMPLETED.")