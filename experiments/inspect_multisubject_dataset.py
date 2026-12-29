from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat

RAW_DIR = Path(__file__).resolve().parents[1] / "datasets" / "raw"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
CSV_DIR = RESULTS_DIR / "CSV"
CSV_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

subjects = range(1, 6)
records = []

variables = [
    "emg", "stimulus", "restimulus",
    "repetition", "rerepetition",
    "subject", "exercise"
]

for subject_id in subjects:

    filename = f"S{subject_id}_E1_A1.mat"
    filepath = RAW_DIR / filename

    print(f"\nInspecting {filename}")

    if not filepath.exists():
        print("[ERROR] File not found")
        continue

    data = loadmat(filepath, variable_names=variables)

    emg = np.squeeze(data["emg"])
    stimulus = np.squeeze(data["stimulus"])
    restimulus = np.squeeze(data["restimulus"])
    repetition = np.squeeze(data["repetition"])
    rerepetition = np.squeeze(data["rerepetition"])

    record = {
        "subject": f"S{subject_id}",
        "filename": filename,
        "emg_samples": emg.shape[0],
        "emg_channels": emg.shape[1],
        "emg_dtype": str(emg.dtype),
        "emg_nan_count": int(np.isnan(emg).sum()),
        "emg_inf_count": int(np.isinf(emg).sum()),
        "stimulus_labels": len(np.unique(stimulus)),
        "restimulus_labels": len(np.unique(restimulus)),
        "repetition_labels": len(np.unique(repetition)),
        "rerepetition_labels": len(np.unique(rerepetition)),
        "emg_mean": float(np.mean(emg)),
        "emg_std": float(np.std(emg)),
    }

    records.append(record)

    print(f"EMG shape: {emg.shape}")
    print(f"EMG dtype: {emg.dtype}")
    print(f"Stimulus labels: {np.unique(stimulus)}")
    print(f"Refined labels: {np.unique(restimulus)}")
    print(f"Repetition labels: {np.unique(repetition)}")
    print(f"Refined repetition labels: {np.unique(rerepetition)}")
    print(f"NaN values: {record['emg_nan_count']}")
    print(f"Inf values: {record['emg_inf_count']}")

    del data, emg

df = pd.DataFrame(records)

output = CSV_DIR / "multisubject_dataset_inspection.csv"
df.to_csv(output, index=False)

print("\n========== FINAL SUMMARY ==========")
print(df.to_string(index=False))
print(f"\nReport saved: {output}")