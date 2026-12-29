"""Fast 40-subject LOSO + k=0..3 calibration baseline (Hudgins TD + LogisticRegression).

Uses centralized constants from src/config.py and dual-granularity scoring
from src/05_phase4_eval/m9_upgrades.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
PHASE4_DIR = Path(__file__).resolve().parent
if str(PHASE4_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE4_DIR))

from src import config
from m9_upgrades import evaluate_window_and_trial_f1


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_hudgins_features(X: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Extract MAV, RMS, WL, ZC, SSC from (N, T, C) windows -> (N, 5*C) float32."""
    X = X.astype(np.float32, copy=False)
    mav = np.mean(np.abs(X), axis=1)
    rms = np.sqrt(np.mean(X * X, axis=1) + eps)
    diff = np.diff(X, axis=1)
    wl = np.sum(np.abs(diff), axis=1)

    # Zero Crossings (ZC)
    zc = np.sum(((X[:, :-1, :] * X[:, 1:, :]) < 0) & (np.abs(diff) > eps), axis=1).astype(np.float32)

    # Slope Sign Changes (SSC)
    d1 = X[:, 1:-1, :] - X[:, :-2, :]
    d2 = X[:, 1:-1, :] - X[:, 2:, :]
    ssc = np.sum(((d1 * d2) > 0) & ((np.abs(d1) > eps) | (np.abs(d2) > eps)), axis=1).astype(np.float32)

    return np.concatenate([mav, rms, wl, zc, ssc], axis=1).astype(np.float32)


def fit_zscore(x: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True) + eps
    return mean, std


def apply_zscore(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x - mean) / std


def load_all_subjects_features(subjects: tuple[str, ...], data_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    """Load S*_windows.npz once and extract Hudgins features for every subject."""
    cache = {}
    t0 = time.time()
    for subj in subjects:
        npz_path = data_dir / f"{subj}_windows.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing {npz_path}")
        d = np.load(npz_path)
        X_feat = extract_hudgins_features(d["X"])
        y = d["y"].astype(int)
        if y.min() == 1 and y.max() == config.N_CLASSES:
            y = y - 1  # normalize 1..17 -> 0..16
        cache[subj] = {
            "F": X_feat,
            "y": y,
            "rep": d["rep"].astype(int),
            "trial_id": d["trial_id"].astype(int),
        }
    print(f"[OK] Loaded & extracted Hudgins features for {len(subjects)} subjects in {time.time() - t0:.1f}s")
    return cache


def export_eval_logits(out_dir: Path, subject: str, probs_17: np.ndarray, y_0to16: np.ndarray, trial_id: np.ndarray) -> None:
    """Export real probabilities as 18-class logits (0=Rest, 1..17=M1..M17) for Streamlit inspector."""
    out_dir.mkdir(parents=True, exist_ok=True)
    eps = 1e-7
    probs_18 = np.zeros((len(probs_17), config.N_CLASSES + 1), dtype=np.float32)
    probs_18[:, 1:] = np.clip(probs_17, eps, 1.0)
    probs_18[:, 0] = eps
    probs_18 /= probs_18.sum(axis=1, keepdims=True)
    logits_18 = np.log(probs_18)
    np.savez_compressed(
        out_dir / f"{subject}_eval_logits.npz",
        logits=logits_18,
        y=(y_0to16 + 1).astype(np.int64),
        trial_id=trial_id.astype(np.int64),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fast 40-subject LOSO Hudgins + LogReg baseline")
    parser.add_argument("--data-dir", type=Path, default=config.DATASETS_DIR / "processed_windows")
    parser.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR / "loso40_calibration")
    parser.add_argument("--logits-dir", type=Path, default=config.RESULTS_DIR / "eval_logits")
    parser.add_argument("--subjects", nargs="*", default=None, help="Optional subset e.g. S1 S2 S3")
    parser.add_argument("--max-iter", type=int, default=200)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_subjs = config.ALL_SUBJECTS
    eval_subjs = tuple(args.subjects) if args.subjects else all_subjs
    k_values = (0, 1, 2, 3)

    cache = load_all_subjects_features(all_subjs, args.data_dir)
    rows = []

    for fold_idx, test_subj in enumerate(eval_subjs, start=1):
        t_fold = time.time()
        train_subjs = [s for s in all_subjs if s != test_subj]

        # Per-subject z-score normalization (prevents leakage across subjects)
        F_raw_list, F_tr_list, y_tr_list = [], [], []
        for s in train_subjs:
            F_raw_list.append(cache[s]["F"])
            m_s, std_s = fit_zscore(cache[s]["F"])
            F_tr_list.append(apply_zscore(cache[s]["F"], m_s, std_s))
            y_tr_list.append(cache[s]["y"])
        F_train = np.concatenate(F_tr_list, axis=0)
        y_train = np.concatenate(y_tr_list, axis=0)
        m_src, std_src = fit_zscore(np.concatenate(F_raw_list, axis=0))

        # Source-domain base model (k=0)
        clf_base = LogisticRegression(
            alpha=1.0, max_iter=args.max_iter, solver="lbfgs", random_state=config.RANDOM_SEED + fold_idx
        )
        clf_base.fit(F_train, y_train)

        test_d = cache[test_subj]

        for k in k_values:
            cal_mask = test_d["rep"] <= k
            eval_mask = test_d["rep"] > k

            y_eval = test_d["y"][eval_mask]
            tid_eval = test_d["trial_id"][eval_mask]

            if k == 0:
                F_eval = apply_zscore(test_d["F"][eval_mask], m_src, std_src)
                probs = clf_base.predict_proba(F_eval)
                # Export zero-shot logits for Streamlit inspector
                export_eval_logits(args.logits_dir, test_subj, probs, y_eval, tid_eval)
            else:
                m_cal, std_cal = fit_zscore(test_d["F"][cal_mask])
                F_cal = apply_zscore(test_d["F"][cal_mask], m_cal, std_cal)
                y_cal = test_d["y"][cal_mask]
                F_eval = apply_zscore(test_d["F"][eval_mask], m_cal, std_cal)

                # Few-shot target-subject linear classifier blended with source model
                clf_cal = LogisticRegression(
                    alpha=1.0, max_iter=args.max_iter, solver="lbfgs", random_state=config.RANDOM_SEED + fold_idx
                )
                clf_cal.fit(F_cal, y_cal)
                alpha = 0.70  # weight on target calibration model
                probs_src = clf_base.predict_proba(F_eval)
                probs_cal = clf_cal.predict_proba(F_eval)
                probs = alpha * probs_cal + (1.0 - alpha) * probs_src

            metrics = evaluate_window_and_trial_f1(probs, y_eval, tid_eval)
            rows.append(
                {
                    "fold": fold_idx,
                    "subject": test_subj,
                    "k_reps": k,
                    "n_cal_trials": k * config.N_CLASSES,
                    "window_macro_f1": metrics["window_macro_f1"],
                    "trial_macro_f1": metrics["trial_macro_f1"],
                    "n_eval_windows": metrics["n_windows"],
                    "n_eval_trials": metrics["n_trials"],
                }
            )
            print(
                f"[{fold_idx:02d}/{len(eval_subjs)}] {test_subj} k={k} | "
                f"win_F1={metrics['window_macro_f1']:.4f} | "
                f"trial_F1={metrics['trial_macro_f1']:.4f}"
            )
        print(f"    -> {test_subj} finished in {time.time() - t_fold:.1f}s")

    raw_df = pd.DataFrame(rows)
    raw_csv = args.out_dir / "loso40_baseline_raw.csv"
    raw_df.to_csv(raw_csv, index=False)

    summary_df = (
        raw_df.groupby("k_reps")[["window_macro_f1", "trial_macro_f1"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary_csv = args.out_dir / "loso40_baseline_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    meta = {
        "model": "Hudgins_TD_LogReg_Baseline",
        "n_subjects": len(eval_subjs),
        "k_values": list(k_values),
        "seed": config.RANDOM_SEED,
        "raw_csv_sha256": sha256_file(raw_csv),
        "summary_csv_sha256": sha256_file(summary_csv),
    }
    (args.out_dir / "loso40_baseline_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved baseline results -> {args.out_dir}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
