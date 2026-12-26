import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

# Locked settings (matches research/configurations/preprocessing.yaml & evaluation.yaml)
WINDOW_SIZE = 400
STEP_SIZE = 100
TRAIN_SIZES = [5, 10, 20, 39]
OUTER_TEST_SUBJECTS = ["S1", "S6", "S11", "S16", "S21", "S26", "S31", "S36"]
SEEDS = [42, 43, 44]
CLASS_LABELS = [f"M{i}" for i in range(1, 18)]
LABEL_TO_IDX = {lbl: idx for idx, lbl in enumerate(CLASS_LABELS)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_rms_mav(window: np.ndarray) -> np.ndarray:
    """window: (400, 12) -> returns 24-dim [RMS_12, MAV_12]."""
    rms = np.sqrt(np.mean(window ** 2, axis=0))
    mav = np.mean(np.abs(window), axis=0)
    return np.concatenate([rms, mav], axis=0).astype(np.float32)


def precompute_subject_features(data_dir: Path, boundaries_df: pd.DataFrame):
    """Precompute raw (unnormalized) RMS+MAV windows per subject once for fast scaling."""
    cache = {}
    npy_dir = data_dir / "filtered_npy"
    subjects = sorted(boundaries_df["subject"].unique(), key=lambda s: int(s[1:]))

    for s in subjects:
        npy_path = npy_dir / f"{s}_E1_filtered.npy"
        if not npy_path.exists():
            print(f"[SKIP] Missing {npy_path}")
            continue
        sig = np.load(npy_path)  # (T, 12)
        sdf = boundaries_df[boundaries_df["subject"] == s]

        X_list, y_list, trial_ids = [], [], []
        for t_idx, row in enumerate(sdf.itertuples(index=False)):
            start, end = int(row.start_idx), int(row.end_idx)
            lbl_idx = LABEL_TO_IDX[row.label]
            for w_start in range(start, end - WINDOW_SIZE + 1, STEP_SIZE):
                win = sig[w_start : w_start + WINDOW_SIZE]
                X_list.append(extract_rms_mav(win))
                y_list.append(lbl_idx)
                trial_ids.append(t_idx)

        cache[s] = {
            "X": np.stack(X_list, axis=0),
            "y": np.array(y_list, dtype=np.int64),
            "trial_id": np.array(trial_ids, dtype=np.int64),
        }
    return cache


def eval_trial_level(y_win: np.ndarray, probs_win: np.ndarray, trial_ids: np.ndarray):
    """Aggregate window probabilities by trial (mean soft-voting) and compute metrics."""
    y_true_t, y_pred_t = [], []
    for tid in np.unique(trial_ids):
        mask = trial_ids == tid
        y_true_t.append(y_win[mask][0])
        y_pred_t.append(int(np.argmax(probs_win[mask].mean(axis=0))))
    y_true_t = np.array(y_true_t)
    y_pred_t = np.array(y_pred_t)

    return {
        "trial_acc": float(accuracy_score(y_true_t, y_pred_t)),
        "macro_f1": float(f1_score(y_true_t, y_pred_t, average="macro", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_true_t, y_pred_t)),
    }


def main():
    parser = argparse.ArgumentParser(description="M3 (EXP-001..004): 40-Subject Diversity Scaling Curve")
    parser.add_argument("--data-dir", type=Path, required=True, help="Path to processed_40subj directory")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for CSV/plots/manifest")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    boundaries_csv = args.data_dir / "ninapro_db2_e1_40subj_boundaries.csv"
    df = pd.read_csv(boundaries_csv)

    print("Precomputing RMS+MAV windows for all 40 subjects...")
    cache = precompute_subject_features(args.data_dir, df)
    all_subjects = sorted(cache.keys(), key=lambda s: int(s[1:]))
    print(f"Loaded {len(all_subjects)} subjects into memory.\n")

    raw_rows = []

    for test_s in OUTER_TEST_SUBJECTS:
        if test_s not in cache:
            continue
        pool = [s for s in all_subjects if s != test_s]
        X_test_raw = cache[test_s]["X"]
        y_test = cache[test_s]["y"]
        tid_test = cache[test_s]["trial_id"]

        for n_train in TRAIN_SIZES:
            effective_n = min(n_train, len(pool))
            seeds_to_run = [42] if effective_n == len(pool) else SEEDS

            for seed in seeds_to_run:
                rng = np.random.default_rng(seed)
                chosen = sorted(rng.choice(pool, size=effective_n, replace=False).tolist(), key=lambda s: int(s[1:]))

                X_train_raw = np.concatenate([cache[s]["X"] for s in chosen], axis=0)
                y_train = np.concatenate([cache[s]["y"] for s in chosen], axis=0)

                # Strict train-only Z-score normalization
                mu = X_train_raw.mean(axis=0, keepdims=True)
                sd = X_train_raw.std(axis=0, keepdims=True) + 1e-8
                X_train = (X_train_raw - mu) / sd
                X_test = (X_test_raw - mu) / sd

                # 1. Random Forest (200 trees, locked baseline)
                rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
                rf.fit(X_train, y_train)
                rf_metrics = eval_trial_level(y_test, rf.predict_proba(X_test), tid_test)
                raw_rows.append({
                    "test_subject": test_s, "n_train": effective_n, "seed": seed,
                    "model": "RandomForest", **rf_metrics
                })

                # 2. LDA
                lda = LinearDiscriminantAnalysis()
                lda.fit(X_train, y_train)
                lda_metrics = eval_trial_level(y_test, lda.predict_proba(X_test), tid_test)
                raw_rows.append({
                    "test_subject": test_s, "n_train": effective_n, "seed": seed,
                    "model": "LDA", **lda_metrics
                })

            print(f"[DONE] test={test_s} | n_train={effective_n} | RF macro-F1={rf_metrics['macro_f1']:.4f} | LDA macro-F1={lda_metrics['macro_f1']:.4f}")

    res_df = pd.DataFrame(raw_rows)
    raw_csv = args.out_dir / "scaling_curve_raw.csv"
    res_df.to_csv(raw_csv, index=False)

    summary = (
        res_df.groupby(["model", "n_train"], as_index=False)[["macro_f1", "trial_acc", "balanced_acc"]]
        .agg(["mean", "std"])
    )
    summary.columns = ["_".join(col).strip("_") for col in summary.columns.values]
    summary_csv = args.out_dir / "scaling_curve_summary.csv"
    summary.to_csv(summary_csv, index=False)

    # Plot Macro-F1 Scaling Curve
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for model_name, grp in res_df.groupby("model"):
        stats = grp.groupby("n_train")["macro_f1"].agg(["mean", "std"]).reset_index()
        ax.errorbar(
            stats["n_train"], stats["mean"] * 100, yerr=stats["std"] * 100,
            marker="o", capsize=4, linewidth=2, label=model_name
        )
    ax.set_title("M3 (EXP-001..004): Cross-Subject Diversity Scaling Curve (Macro-F1)")
    ax.set_xlabel("Number of Training Subjects (N_train)")
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_xticks(TRAIN_SIZES)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plot_path = args.out_dir / "scaling_curve_macro_f1.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()

    manifest = {
        "milestone": "M3 (EXP-001..004) - Subject Diversity Scaling Curve",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "primary_metric": "macro_f1",
        "outer_test_subjects": OUTER_TEST_SUBJECTS,
        "train_sizes": TRAIN_SIZES,
        "seeds": SEEDS,
        "boundaries_sha256": sha256_file(boundaries_csv),
        "raw_csv": str(raw_csv),
        "summary_csv": str(summary_csv),
        "plot_path": str(plot_path),
    }
    manifest_path = args.out_dir / "scaling_curve_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== SUMMARY (Macro-F1 Mean ± Std) ===")
    print(summary.to_string(index=False))
    print(f"\nSaved plot     : {plot_path}")
    print(f"Saved manifest : {manifest_path}")


if __name__ == "__main__":
    main()
