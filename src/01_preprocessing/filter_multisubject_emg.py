from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

RAW_DIR = Path(__file__).resolve().parents[2] / "datasets" / "raw"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
CSV_DIR = RESULTS_DIR / "CSV"
NPY_DIR = RESULTS_DIR / "NPY"
CSV_DIR.mkdir(parents=True, exist_ok=True)
NPY_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SUBJECTS = range(1, 6)

FS = 2000
LOWCUT = 20
HIGHCUT = 450
FILTER_ORDER = 4

sos = butter(
    FILTER_ORDER,
    [LOWCUT, HIGHCUT],
    btype="bandpass",
    fs=FS,
    output="sos"
)

summary = []

for subject_id in SUBJECTS:

    filename = f"S{subject_id}_E1_A1.mat"
    filepath = RAW_DIR / filename

    print(f"\nProcessing {filename}")

    if not filepath.exists():
        print("[ERROR] File not found")
        continue

    data = loadmat(filepath, variable_names=["emg"])
    emg = data["emg"]

    samples, channels = emg.shape

    filtered = np.empty(
        (samples, channels),
        dtype=np.float32
    )

    for channel in range(channels):

        filtered[:, channel] = sosfiltfilt(
            sos,
            emg[:, channel]
        )

    nan_count = int(np.isnan(filtered).sum())
    inf_count = int(np.isinf(filtered).sum())

    record = {
        "subject": f"S{subject_id}",
        "samples": samples,
        "channels": channels,
        "filter_low_hz": LOWCUT,
        "filter_high_hz": HIGHCUT,
        "filter_order": FILTER_ORDER,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "mean": float(np.mean(filtered)),
        "std": float(np.std(filtered)),
        "min": float(np.min(filtered)),
        "max": float(np.max(filtered)),
        "validation": (
            "PASS"
            if nan_count == 0 and inf_count == 0
            else "FAIL"
        )
    }

    summary.append(record)

    print(f"Shape: {filtered.shape}")
    print(f"Channels: {channels}")
    print(f"NaN: {nan_count}")
    print(f"Inf: {inf_count}")
    print(f"Filtered standard deviation: {record['std']:.8e}")
    print(f"Validation: {record['validation']}")

    # Save filtered signal without loading all subjects into memory.
    output_file = NPY_DIR / f"S{subject_id}_E1_filtered.npy"

    np.save(output_file, filtered)

    print(f"Saved: {output_file}")

    del data, emg, filtered


summary_df = pd.DataFrame(summary)

summary_file = CSV_DIR / "multisubject_filtering_validation.csv"
summary_df.to_csv(summary_file, index=False)

print("\n========== FILTERING SUMMARY ==========")
print(summary_df.to_string(index=False))

print(f"\nSummary saved: {summary_file}")

if len(summary_df) == len(SUBJECTS) and (
    summary_df["validation"] == "PASS"
).all():
    print("\nOVERALL RESULT: ALL SUBJECTS PASSED")
else:
    print("\nOVERALL RESULT: REVIEW REQUIRED")