"""Full 40-subject LOSO + k=0..3 repetition calibration curve template.

Uses centralized constants from src/config.py and dual-granularity scoring
from src/05_phase4_eval/m9_upgrades.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config
from m9_upgrades import evaluate_window_and_trial_f1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fit_zscore_stats(x: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """Fit mean/std strictly on training/calibration data (no test leakage)."""
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True) + eps
    return mean, std


def apply_zscore(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x - mean) / std


# ---------------------------------------------------------------------------
# Dataset hook (replace with your real feature/window loader)
# ---------------------------------------------------------------------------
def load_subject_arrays(subject: str, data_dir: Path) -> dict[str, np.ndarray]:
    """Load pre-extracted windows for one subject.

    Expected keys:
        X:          (N_windows, n_features) or (N_windows, T, C)
        y:          (N_windows,) class indices in 0..16
        rep:        (N_windows,) repetition id in 1..6
        trial_id:   (N_windows,) unique trial identifier within the subject
    """
    npz_path = data_dir / f"{subject}_windows.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Missing {npz_path}. Export per-subject .npz files or replace load_subject_arrays()."
        )
    data = np.load(npz_path)
    return {
        "X": data["X"],
        "y": (data["y"].astype(int) - 1) if (data["y"].min() == 1 and data["y"].max() == config.N_CLASSES) else data["y"].astype(int),
        "rep": data["rep"].astype(int),
        "trial_id": data["trial_id"],
    }


# ---------------------------------------------------------------------------
# Model hooks (plug in your M7/M9/TinyMyo model here)
# ---------------------------------------------------------------------------
def train_base_model(X_train: np.ndarray, y_train: np.ndarray, seed: int):
    """Train the source-domain base model on the 39 training subjects."""
    # Example placeholder: replace with PyTorch M9/TinyMyo or sklearn classifier
    raise NotImplementedError("Plug your base model training into train_base_model().")


def calibrate_and_predict(
    base_model,
    X_cal: np.ndarray | None,
    y_cal: np.ndarray | None,
    X_test: np.ndarray,
    k_reps: int,
    seed: int,
) -> np.ndarray:
    """Optionally adapt base_model on k_reps calibration trials, then predict probs on X_test.

    Returns:
        probs: ndarray of shape (len(X_test), config.N_CLASSES)
    """
    raise NotImplementedError("Plug your fine-tuning/adaptation + predict_proba into calibrate_and_predict().")


# ---------------------------------------------------------------------------
# Main LOSO + k=0..3 calibration loop
# ---------------------------------------------------------------------------
def run_experiment(
    subjects: tuple[str, ...],
    data_dir: Path,
    out_dir: Path,
    k_values: tuple[int, ...] = (0, 1, 2, 3),
    seed: int = config.RANDOM_SEED,
    dry_run: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    if dry_run:
        print(f"[DRY-RUN] Validating 40-subject LOSO plan: {len(subjects)} subjects, k={k_values}")
        for fold_idx, test_subj in enumerate(subjects, start=1):
            train_subjs = [s for s in subjects if s != test_subj]
            assert len(train_subjs) == len(subjects) - 1
            for k in k_values:
                cal_reps = list(range(1, k + 1))
                eval_reps = list(range(k + 1, config.N_REPS + 1))
                rows.append(
                    {
                        "fold": fold_idx,
                        "test_subject": test_subj,
                        "n_train_subjects": len(train_subjs),
                        "k_reps": k,
                        "cal_reps": str(cal_reps),
                        "eval_reps": str(eval_reps),
                        "n_cal_trials_expected": k * config.N_CLASSES,
                        "n_eval_trials_expected": len(eval_reps) * config.N_CLASSES,
                    }
                )
        plan_csv = out_dir / "loso40_calibration_plan_dryrun.csv"
        pd.DataFrame(rows).to_csv(plan_csv, index=False)
        print(f"[DRY-RUN OK] {len(rows)} fold×k configurations verified -> {plan_csv}")
        return

    # Real execution
    for fold_idx, test_subj in enumerate(subjects, start=1):
        train_subjs = [s for s in subjects if s != test_subj]
        test_data = load_subject_arrays(test_subj, data_dir)

        X_tr_list, y_tr_list = [], []
        for s in train_subjs:
            d = load_subject_arrays(s, data_dir)
            m_s, std_s = fit_zscore_stats(d["X"])
            X_tr_list.append(apply_zscore(d["X"], m_s, std_s))
            y_tr_list.append(d["y"])
        X_train = np.concatenate(X_tr_list, axis=0)
        y_train = np.concatenate(y_tr_list, axis=0)

        base_model = train_base_model(X_train, y_train, seed=seed + fold_idx)

        for k in k_values:
            cal_mask = test_data["rep"] <= k
            eval_mask = test_data["rep"] > k

            # Leak-free normalization: fit on calibration reps when k>0,
            # otherwise fall back to source-domain mean/std (or unlabeled online stats if specified)
            if k > 0:
                m_cal, std_cal = fit_zscore_stats(test_data["X"][cal_mask])
                X_cal = apply_zscore(test_data["X"][cal_mask], m_cal, std_cal)
                y_cal = test_data["y"][cal_mask]
                X_eval = apply_zscore(test_data["X"][eval_mask], m_cal, std_cal)
            else:
                m_src, std_src = fit_zscore_stats(X_train)
                X_cal, y_cal = None, None
                X_eval = apply_zscore(test_data["X"][eval_mask], m_src, std_src)

            y_eval = test_data["y"][eval_mask]
            tid_eval = test_data["trial_id"][eval_mask]

            probs = calibrate_and_predict(
                base_model=base_model,
                X_cal=X_cal,
                y_cal=y_cal,
                X_test=X_eval,
                k_reps=k,
                seed=seed + fold_idx * 10 + k,
            )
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
                f"[{fold_idx:02d}/{len(subjects)}] {test_subj} k={k} | "
                f"win_F1={metrics['window_macro_f1']:.4f} | "
                f"trial_F1={metrics['trial_macro_f1']:.4f}"
            )

    raw_df = pd.DataFrame(rows)
    raw_csv = out_dir / "loso40_calibration_raw.csv"
    raw_df.to_csv(raw_csv, index=False)

    summary_df = (
        raw_df.groupby("k_reps")[["window_macro_f1", "trial_macro_f1"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary_csv = out_dir / "loso40_calibration_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    meta = {
        "n_subjects": len(subjects),
        "k_values": list(k_values),
        "seed": seed,
        "raw_csv_sha256": sha256_file(raw_csv),
        "summary_csv_sha256": sha256_file(summary_csv),
    }
    (out_dir / "loso40_calibration_manifest.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"Saved results and manifest to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Full 40-subject LOSO + k=0..3 calibration curve")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=config.DATASETS_DIR / "processed_windows",
        help="Directory containing per-subject S*_windows.npz files",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=config.RESULTS_DIR / "loso40_calibration",
        help="Output directory for CSVs and SHA-256 manifest",
    )
    parser.add_argument("--dry-run", action="store_true", help="Verify all 40x4 fold plans without training")
    args = parser.parse_args()

    run_experiment(
        subjects=config.ALL_SUBJECTS,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        k_values=(0, 1, 2, 3),
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
