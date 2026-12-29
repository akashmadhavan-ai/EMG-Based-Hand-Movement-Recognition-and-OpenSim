import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from pathlib import Path

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE = Path(__file__).resolve().parents[1]

DATA_FILE = BASE / "datasets/raw/S1_E1_A1.mat"
OUT = BASE / "results"

FS = 2000
WINDOW = 200
MOVEMENT_ID = 6
NORM_POINTS = 101

OUT.mkdir(exist_ok=True)

CHANNELS = {
    11: "Biceps CH11",
    12: "Triceps CH12"
}

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading EMG data...")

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

# --------------------------------------------------
# FILTER
# --------------------------------------------------

sos = butter(
    4,
    [20, 450],
    btype="bandpass",
    fs=FS,
    output="sos"
)

filtered = sosfiltfilt(
    sos,
    emg,
    axis=0
)

# --------------------------------------------------
# IDENTIFY TRIALS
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

if len(starts) != 6:
    raise ValueError("Expected six repetitions.")

# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

grid = np.linspace(0, 100, NORM_POINTS)

normalized_curves = {
    channel: [] for channel in CHANNELS
}

metrics = []

for start, end in zip(starts, ends):

    rep_values = np.unique(repetition[start:end])

    if len(rep_values) != 1:
        raise ValueError("Inconsistent repetition labels.")

    rep = int(rep_values[0])

    duration = (end - start) / FS

    for channel, name in CHANNELS.items():

        signal = filtered[start:end, channel - 1]

        usable = (len(signal) // WINDOW) * WINDOW

        windows = signal[:usable].reshape(
            -1, WINDOW
        )

        rms = np.sqrt(
            np.mean(windows ** 2, axis=1)
        )

        time = (
            np.arange(len(rms)) + 0.5
        ) * WINDOW / FS

        normalized_time = time / duration * 100

        # Interpolate onto common normalized time grid
        curve = np.interp(
            grid,
            normalized_time,
            rms
        )

        normalized_curves[channel].append(curve)

        peak_index = np.argmax(rms)

        metrics.append({
            "movement": MOVEMENT_ID,
            "repetition": rep,
            "channel": channel,
            "channel_name": name,
            "duration_seconds": duration,
            "mean_RMS": np.mean(rms),
            "std_RMS_within_trial": np.std(rms, ddof=1),
            "peak_RMS": rms[peak_index],
            "peak_time_seconds": time[peak_index],
            "peak_time_percent": normalized_time[peak_index]
        })

# --------------------------------------------------
# REPETITION METRICS
# --------------------------------------------------

metrics_df = pd.DataFrame(metrics)

metrics_file = (
    OUT / "movement6_repetition_metrics.csv"
)

metrics_df.to_csv(metrics_file, index=False)

# --------------------------------------------------
# OVERALL SUMMARY
# --------------------------------------------------

summary = (
    metrics_df.groupby(
        ["channel", "channel_name"]
    )
    .agg(
        mean_RMS=("mean_RMS", "mean"),
        std_RMS=("mean_RMS", "std"),
        mean_peak_RMS=("peak_RMS", "mean"),
        mean_peak_time_percent=("peak_time_percent", "mean"),
        repetitions=("repetition", "count")
    )
    .reset_index()
)

summary["CV_percent"] = (
    summary["std_RMS"] /
    summary["mean_RMS"] * 100
)

summary_file = (
    OUT / "movement6_signal_consistency_summary.csv"
)

summary.to_csv(summary_file, index=False)

# --------------------------------------------------
# NORMALIZED CURVE STATISTICS
# --------------------------------------------------

curve_rows = []

for channel, name in CHANNELS.items():

    curves = np.array(normalized_curves[channel])

    mean_curve = np.mean(curves, axis=0)

    std_curve = np.std(curves, axis=0, ddof=1)

    for i, percentage in enumerate(grid):

        curve_rows.append({
            "channel": channel,
            "channel_name": name,
            "normalized_time_percent": percentage,
            "mean_RMS": mean_curve[i],
            "std_RMS": std_curve[i]
        })

curve_df = pd.DataFrame(curve_rows)

curve_file = (
    OUT / "movement6_normalized_curve_statistics.csv"
)

curve_df.to_csv(curve_file, index=False)

# --------------------------------------------------
# PLOT MEAN +/- STANDARD DEVIATION
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 1,
    figsize=(12, 9)
)

for ax, channel, name in zip(
    axes,
    CHANNELS,
    CHANNELS.values()
):

    curves = np.array(normalized_curves[channel])

    mean_curve = curves.mean(axis=0)

    std_curve = curves.std(axis=0, ddof=1)

    ax.plot(
        grid,
        mean_curve,
        linewidth=2,
        label="Mean RMS"
    )

    ax.fill_between(
        grid,
        mean_curve - std_curve,
        mean_curve + std_curve,
        alpha=0.25,
        label="Mean ± 1 SD"
    )

    ax.set_title(name)
    ax.set_xlabel("Normalized movement time (%)")
    ax.set_ylabel("RMS amplitude")
    ax.set_xlim(0, 100)
    ax.grid(True)
    ax.legend()

plt.suptitle(
    "Movement 6: Mean EMG RMS ± Standard Deviation"
)

plt.tight_layout()

plot_file = (
    OUT / "movement6_mean_rms_standard_deviation.png"
)

plt.savefig(plot_file, dpi=150)
plt.close()

# --------------------------------------------------
# FINAL REPORT
# --------------------------------------------------

print("\nREPETITION METRICS")
print("=" * 65)

print(
    metrics_df[
        [
            "repetition",
            "channel_name",
            "mean_RMS",
            "peak_RMS",
            "peak_time_percent"
        ]
    ].to_string(index=False)
)

print("\nOVERALL CONSISTENCY")
print("=" * 65)

print(summary.to_string(index=False))

print("\nGENERATED FILES")
print(metrics_file)
print(summary_file)
print(curve_file)
print(plot_file)

print("\nANALYSIS COMPLETED.")