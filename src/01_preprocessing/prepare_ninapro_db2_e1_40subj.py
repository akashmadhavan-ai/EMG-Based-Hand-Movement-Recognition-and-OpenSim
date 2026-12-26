import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, filtfilt

# Locked preprocessing config (matches research/configurations/preprocessing.yaml)
FS_HZ = 2000
FILTER_ORDER = 4
LOWCUT_HZ = 20.0
HIGHCUT_HZ = 450.0
NUM_CLASSES = 17
EXPECTED_REPS = list(range(1, 7))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def bandpass_filter(sig: np.ndarray) -> np.ndarray:
    nyq = 0.5 * FS_HZ
    b, a = butter(FILTER_ORDER, [LOWCUT_HZ / nyq, HIGHCUT_HZ / nyq], btype="band")
    return filtfilt(b, a, sig, axis=0).astype(np.float32)


def extract_trials(subject_id: int, stimulus: np.ndarray, repetition: np.ndarray):
    """Extract contiguous (start_idx, end_idx, label, rep) for Exercise 1 (labels 1..17)."""
    rows = []
    stim = stimulus.ravel().astype(int)
    rep = repetition.ravel().astype(int)
    n = len(stim)
    i = 0
    while i < n:
        lbl = stim[i]
        r = rep[i]
        if 1 <= lbl <= NUM_CLASSES and 1 <= r <= 6:
            j = i + 1
            while j < n and stim[j] == lbl and rep[j] == r:
                j += 1
            rows.append({
                "subject": f"S{subject_id}",
                "label": f"M{lbl}",
                "rep": r,
                "start_idx": i,
                "end_idx": j,
                "num_samples": j - i,
            })
            i = j
        else:
            i += 1
    return rows


def main():
    parser = argparse.ArgumentParser(description="Prepare NinaPro DB2 Exercise 1 (up to 40 subjects)")
    parser.add_argument("--raw-dir", type=Path, required=True, help="Folder containing S*_E1_A1.mat files")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed_40subj"), help="Output directory")
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 41)), help="Subject IDs 1..40")
    args = parser.parse_args()

    npy_dir = args.out_dir / "filtered_npy"
    npy_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    report = []
    raw_hashes = {}

    for s in args.subjects:
        mat_path = args.raw_dir / f"S{s}_E1_A1.mat"
        if not mat_path.exists():
            print(f"[MISSING] S{s}: {mat_path}")
            report.append({"subject": f"S{s}", "status": "MISSING", "trials": 0, "classes": 0})
            continue

        try:
            mat = loadmat(str(mat_path))
            emg = mat["emg"].astype(np.float32)          # (T, 12)
            stim = mat["restimulus"] if "restimulus" in mat else mat["stimulus"]
            rep = mat["rerepetition"] if "rerepetition" in mat else mat["repetition"]

            filtered = bandpass_filter(emg)
            out_npy = npy_dir / f"S{s}_E1_filtered.npy"
            np.save(out_npy, filtered)

            rows = extract_trials(s, stim, rep)
            all_rows.extend(rows)

            uniq_classes = sorted({r["label"] for r in rows})
            raw_hashes[mat_path.name] = sha256_file(mat_path)
            status = "OK" if len(uniq_classes) == NUM_CLASSES else f"PARTIAL_{len(uniq_classes)}_CLASSES"
            print(f"[{status}] S{s}: shape={filtered.shape}, trials={len(rows)}, classes={len(uniq_classes)}")
            report.append({"subject": f"S{s}", "status": status, "trials": len(rows), "classes": len(uniq_classes)})
        except Exception as e:
            print(f"[ERROR] S{s}: {e}")
            report.append({"subject": f"S{s}", "status": f"ERROR: {e}", "trials": 0, "classes": 0})

    boundaries_csv = args.out_dir / "ninapro_db2_e1_40subj_boundaries.csv"
    pd.DataFrame(all_rows).to_csv(boundaries_csv, index=False)

    report_csv = args.out_dir / "subject_validation_report.csv"
    pd.DataFrame(report).to_csv(report_csv, index=False)

    manifest = {
        "milestone": "M2 (GAP-001) - 40-Subject Dataset Preparation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "preprocessing": {
            "fs_hz": FS_HZ,
            "filter": f"{FILTER_ORDER}th-order zero-phase Butterworth bandpass ({LOWCUT_HZ}-{HIGHCUT_HZ} Hz)",
        },
        "boundaries_csv": str(boundaries_csv),
        "boundaries_sha256": sha256_file(boundaries_csv),
        "num_subjects_ok": sum(1 for r in report if r["status"] == "OK"),
        "raw_mat_sha256": raw_hashes,
    }
    manifest_path = args.out_dir / "dataset_40subj_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDone! OK subjects: {manifest['num_subjects_ok']} / {len(args.subjects)}")
    print(f"Boundaries CSV : {boundaries_csv}")
    print(f"Validation CSV : {report_csv}")
    print(f"Manifest JSON  : {manifest_path}")


if __name__ == "__main__":
    main()
