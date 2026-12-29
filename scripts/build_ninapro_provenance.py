import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = Path(r"D:\kagglehub_cache\datasets\pasanjayaweera\ninapro-db2-mat\versions\1")
OUT_CSV = REPO_ROOT / "results" / "ninapro_db2_e1_provenance.csv"

# Match your pipeline defaults (2000 Hz, 300 ms window, 50 ms stride)
WIN_SIZE = 600
STRIDE = 100


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def count_windows(n_samples: int, win_size: int = WIN_SIZE, stride: int = STRIDE) -> int:
    if n_samples < win_size:
        return 0
    return (n_samples - win_size) // stride + 1


def extract_trials_and_windows(restimulus: np.ndarray, rerepetition: np.ndarray | None):
    labels = restimulus.reshape(-1).astype(int)
    # Identify contiguous non-zero movement segments (trials)
    nonzero = (labels > 0).astype(int)
    starts = np.where(np.diff(np.concatenate(([False], nonzero))) == 1)[0]
    ends = np.where(np.diff(np.concatenate((nonzero, [False]))) == -1)[0]

    n_trials = int(len(starts))
    n_windows = 0
    unique_classes = sorted(set(labels[nonzero].tolist()))
    unique_reps = (
        sorted(set(rerepetition.reshape(-1)[nonzero].astype(int).tolist()))
        if rerepetition is not None
        else []
    )

    for s, e in zip(starts, ends):
        seg_len = int(e - s)
        n_windows += count_windows(seg_len)

    return n_trials, n_windows, len(unique_classes), unique_reps


def subject_sort_key(path: Path) -> int:
    m = re.search(r"S(\d+)_", path.name, flags=re.IGNORECASE)
    return int(m.group(1)) if m else 9999


def main():
    mat_files = sorted(RAW_DIR.glob("S*_E1_A1.mat"), key=subject_sort_key)
    if not mat_files:
        raise FileNotFoundError(f"No S*_E1_A1.mat files found in {RAW_DIR}")

    rows = []
    for mat_path in mat_files:
        mat = loadmat(str(mat_path), variable_names=["emg", "restimulus", "rerepetition"])
        emg = mat["emg"]
        restimulus = mat["restimulus"]
        rerepetition = mat.get("rerepetition", None)

        n_samples, n_channels = emg.shape
        n_trials, n_windows, n_classes, reps = extract_trials_and_windows(restimulus, rerepetition)
        checksum = sha256_file(mat_path)

        m = re.search(r"(S\d+)_", mat_path.name, flags=re.IGNORECASE)
        subject_id = m.group(1).upper() if m else mat_path.stem

        rows.append({
            "subject": subject_id,
            "filename": mat_path.name,
            "n_samples": int(n_samples),
            "n_channels": int(n_channels),
            "n_classes": int(n_classes),
            "n_reps": int(len(reps)),
            "n_trials": n_trials,
            "n_windows_w600_s100": n_windows,
            "file_size_bytes": mat_path.stat().st_size,
            "sha256": checksum,
        })
        print(f"[OK] {subject_id:>3} | trials={n_trials:3d} | windows={n_windows:4d} | sha256={checksum[:12]}...")

    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    print("\n=== NINAPRO DB2 E1 PROVENANCE SUMMARY ===")
    print(f"Subjects scanned : {len(df)}")
    print(f"Total trials     : {df['n_trials'].sum()}")
    print(f"Total windows    : {df['n_windows_w600_s100'].sum()} (W={WIN_SIZE}, stride={STRIDE})")
    print(f"Saved CSV        : {OUT_CSV}")


if __name__ == "__main__":
    main()