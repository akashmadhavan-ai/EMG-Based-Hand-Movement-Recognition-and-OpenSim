"""Build processed per-subject window .npz files directly from local NinaPro DB2 .mat files.

Reads S*_E1_A1.mat from kagglehub_cache, applies 4th-order Butterworth bandpass filtering
(20-450 Hz @ 2000 Hz from src/config.py), segments pure-movement trials into sliding windows,
and saves S*_windows.npz with keys:
    X:         (N_windows, WIN_SIZE, N_CHANNELS) float32
    y:         (N_windows,) int64 in 1..17 (0=Rest excluded by default, or use --include-rest)
    rep:       (N_windows,) int64 in 1..6 (0 for Rest)
    trial_id:  (N_windows,) int64 unique trial identifier within the subject
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, sosfilt, sosfiltfilt

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import config


def extract_segments(labels: np.ndarray, reps: np.ndarray, include_rest: bool = False):
    """Find contiguous (start, end, label, rep) trial segments safely without bool-diff bugs."""
    n = len(labels)
    if n == 0:
        return []

    changed = np.empty(n, dtype=bool)
    changed[0] = True
    changed[1:] = (labels[1:] != labels[:-1]) | (reps[1:] != reps[:-1])
    starts = np.flatnonzero(changed)
    ends = np.append(starts[1:], n)

    segments = []
    for s, e in zip(starts, ends):
        lbl = int(labels[s])
        rep = int(reps[s])
        if not include_rest and lbl == 0:
            continue
        segments.append((int(s), int(e), lbl, rep))
    return segments


def process_subject(
    mat_path: Path,
    out_dir: Path,
    sos: np.ndarray,
    win_size: int = config.WIN_SIZE,
    stride: int = config.STRIDE,
    causal: bool = False,
    include_rest: bool = False,
) -> dict:
    mat = loadmat(str(mat_path), variable_names=["emg", "restimulus", "rerepetition"])
    emg = mat["emg"].astype(np.float64)
    labels = mat["restimulus"].reshape(-1).astype(int)
    reps = mat["rerepetition"].reshape(-1).astype(int)

    if causal:
        emg_filt = sosfilt(sos, emg, axis=0)
    else:
        emg_filt = sosfiltfilt(sos, emg, axis=0)

    segments = extract_segments(labels, reps, include_rest=include_rest)

    X_list, y_list, rep_list, tid_list = [], [], [], []
    trial_counter = 0
    for s, e, lbl, rep in segments:
        seg_len = e - s
        if seg_len < win_size:
            continue
        trial_counter += 1
        for w_start in range(s, e - win_size + 1, stride):
            X_list.append(emg_filt[w_start : w_start + win_size, :].astype(np.float32))
            y_list.append(lbl)
            rep_list.append(rep)
            tid_list.append(trial_counter)

    subject = mat_path.stem.split("_")[0]
    out_path = out_dir / f"{subject}_windows.npz"

    X_arr = np.stack(X_list, axis=0) if X_list else np.empty((0, win_size, emg.shape[1]), dtype=np.float32)
    y_arr = np.asarray(y_list, dtype=np.int64)
    rep_arr = np.asarray(rep_list, dtype=np.int64)
    tid_arr = np.asarray(tid_list, dtype=np.int64)

    np.savez_compressed(out_path, X=X_arr, y=y_arr, rep=rep_arr, trial_id=tid_arr)
    return {
        "subject": subject,
        "status": "OK" if len(y_arr) > 0 else "EMPTY",
        "n_windows": int(len(y_arr)),
        "n_trials": int(trial_counter),
        "n_classes": int(len(np.unique(y_arr))) if len(y_arr) > 0 else 0,
        "out_file": out_path.name,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build S*_windows.npz from NinaPro DB2 E1 .mat files")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(r"D:\kagglehub_cache\datasets\pasanjayaweera\ninapro-db2-mat\versions\1"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=config.DATASETS_DIR / "processed_windows",
    )
    parser.add_argument("--subjects", nargs="*", default=None, help="Optional subset e.g. S1 S2")
    parser.add_argument("--causal", action="store_true", help="Use causal sosfilt instead of zero-phase sosfiltfilt")
    parser.add_argument("--include-rest", action="store_true", help="Include Rest (class 0) windows")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sos = butter(
        N=config.FILTER_ORDER,
        Wn=[config.BANDPASS_LOW_HZ, config.BANDPASS_HIGH_HZ],
        btype="bandpass",
        fs=config.FS,
        output="sos",
    )

    target_subjects = tuple(args.subjects) if args.subjects else config.ALL_SUBJECTS
    rows = []
    for subj in target_subjects:
        mat_path = args.raw_dir / f"{subj}_E1_A1.mat"
        if not mat_path.exists():
            print(f"[MISSING] {mat_path}")
            rows.append({"subject": subj, "status": "MISSING", "n_windows": 0, "n_trials": 0, "n_classes": 0, "out_file": ""})
            continue
        info = process_subject(
            mat_path=mat_path,
            out_dir=args.out_dir,
            sos=sos,
            causal=args.causal,
            include_rest=args.include_rest,
        )
        rows.append(info)
        print(
            f"[{info['status']}] {subj}: {info['n_windows']} windows, "
            f"{info['n_trials']} trials, {info['n_classes']} classes -> {info['out_file']}"
        )

    report_csv = args.out_dir / "windows_build_report.csv"
    pd.DataFrame(rows).to_csv(report_csv, index=False)
    print(f"Saved report -> {report_csv}")


if __name__ == "__main__":
    main()
