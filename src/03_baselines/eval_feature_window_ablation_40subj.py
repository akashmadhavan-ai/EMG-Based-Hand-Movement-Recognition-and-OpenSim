import argparse
import gc
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

# Locked outer split matching M3 (EXP-001..004)
OUTER_TEST_SUBJECTS = ["S1", "S6", "S11", "S16", "S21", "S26", "S31", "S36"]
WINDOW_SIZES = [200, 400, 600]
STEP_SIZE = 100
FEATURE_SETS = ["RMS_MAV", "Hudgins_TD", "RMS_Hudgins"]
CLASS_LABELS = [f"M{i}" for i in range(1, 18)]
LABEL_TO_IDX = {lbl: idx for idx, lbl in enumerate(CLASS_LABELS)}
SEED = 42


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_features(win: np.ndarray, feat_set: str) -> np.ndarray:
    """win: (W, 12) -> 1D float32 feature vector."""
    rms = np.sqrt(np.mean(win ** 2, axis=0))
    mav = np.mean(np.abs(win), axis=0)
    if feat_set == "RMS_MAV":
        return np.concatenate([rms, mav], axis=0).astype(np.float32)

    wl = np.sum(np.abs(np.diff(win, axis=0)), axis=0)
    eps = 1e-4
    x1, x2 = win[:-1], win[1:]
    zc = np.sum(((x1 * x2) < 0) & (np.abs(x1 - x2) >= eps), axis=0).astype(np.float32)
    dx1 = win[1:-1] - win[:-2]
    dx2 = win[1:-1] - win[2:]
    ssc = np.sum(((dx1 * dx2) > 0) & ((np.abs(dx1) >= eps) | (np.abs(dx2) >= eps)), axis=0).astype(np.float32)

    if feat_set == "Hudgins_TD":
        return np.concatenate([mav, wl, zc, ssc], axis=0).astype(np.float32)
    if feat_set == "RMS_Hudgins":
        return np.concatenate([rms, mav, wl, zc, ssc], axis=0).astype(np.float32)
    raise ValueError(f"Unknown feature set: {feat_set}")


def precompute_cache(data_dir: Path, df: pd.DataFrame, win_size: int):
    npy_dir = data_dir / "filtered_npy"
    subjects = sorted(df["subject"].unique(), key=lambda s: int(s[1:]))
    cache = {}
    for s in subjects:
        npy_path = npy_dir / f"{s}_E1_filtered.npy"
        if not npy_path.exists():
            continue
        sig = np.load(npy_path)
        sdf = df[df["subject"] == s]
        X_list, y_list, trial_ids = [], [], []
        for t_idx, row in enumerate(sdf.itertuples(index=False)):
            start, end = int(row.start_idx), int(row.end_idx)
            lbl_idx = LABEL_TO_IDX[row.label]
            for w_start in range(start, end - win_size + 1, STEP_SIZE):
                win = sig[w_start : w_start + win_size]
                X_list.append(extract_features(win, "RMS_Hudgins"))
                y_list.append(lbl_idx)
                trial_ids.append(t_idx)
        cache[s] = {
            "X60": np.stack(X_list, axis=0),
            "y": np.array(y_list, dtype=np.int64),
            "trial_id": np.array(trial_ids, dtype=np.int64),
        }
    return cache


def slice_features(X60: np.ndarray, feat_set: str) -> np.ndarray:
    if feat_set == "RMS_MAV":
        return X60[:, :24]
    if feat_set == "Hudgins_TD":
        return X60[:, 12:60]
    return X60


def eval_trial_level(y_win: np.ndarray, probs_win: np.ndarray, trial_ids: np.ndarray):
    y_true_t, y_pred_t = [], []
    for tid in np.unique(trial_ids):
        mask = trial_ids == tid
        y_true_t.append(y_win[mask][0])
        y_pred_t.append(int(np.argmax(probs_win[mask].mean(axis=0))))
    y_true_t, y_pred_t = np.array(y_true_t), np.array(y_pred_t)
    return {
        "trial_acc": float(accuracy_score(y_true_t, y_pred_t)),
        "macro_f1": float(f1_score(y_true_t, y_pred_t, average="macro", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_true_t, y_pred_t)),
    }


def main():
    parser = argparse.ArgumentParser(description="M4 (GAP-002): Feature & Window Ablation (40 Subjects)")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-jobs", type=int, default=4, help="Parallel CPU workers (lower = less RAM)")
    parser.add_argument("--max-depth", type=int, default=20, help="Cap tree depth to prevent OOM")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    boundaries_csv = args.data_dir / "ninapro_db2_e1_40subj_boundaries.csv"
    df = pd.read_csv(boundaries_csv)

    raw_rows = []
    for win_size in WINDOW_SIZES:
        print(f"\n=== Window Size: {win_size} samples (step={STEP_SIZE}) ===")
        cache = precompute_cache(args.data_dir, df, win_size)
        all_subjects = sorted(cache.keys(), key=lambda s: int(s[1:]))

        for feat_set in FEATURE_SETS:
            for test_s in OUTER_TEST_SUBJECTS:
                if test_s not in cache:
                    continue
                train_subjs = [s for s in all_subjects if s != test_s]

                X_train_raw = np.concatenate([slice_features(cache[s]["X60"], feat_set) for s in train_subjs], axis=0)
                y_train = np.concatenate([cache[s]["y"] for s in train_subjs], axis=0)
                X_test_raw = slice_features(cache[test_s]["X60"], feat_set)
                y_test = cache[test_s]["y"]
                tid_test = cache[test_s]["trial_id"]

                # Strict train-only Z-score normalization (float32 saves 50% RAM)
                mu = X_train_raw.mean(axis=0, keepdims=True)
                sd = X_train_raw.std(axis=0, keepdims=True) + 1e-8
                X_train = ((X_train_raw - mu) / sd).astype(np.float32)
                X_test = ((X_test_raw - mu) / sd).astype(np.float32)
                del X_train_raw, X_test_raw

                for model_name, clf in [
                    ("RandomForest", RandomForestClassifier(
                        n_estimators=150, max_depth=args.max_depth, min_samples_leaf=4,
                        random_state=SEED, n_jobs=args.n_jobs
                    )),
                    ("ExtraTrees", ExtraTreesClassifier(
                        n_estimators=150, max_depth=args.max_depth, min_samples_leaf=4,
                        random_state=SEED, n_jobs=args.n_jobs
                    )),
                ]:
                    clf.fit(X_train, y_train)
                    metrics = eval_trial_level(y_test, clf.predict_proba(X_test), tid_test)
                    raw_rows.append({
                        "win_size": win_size,
                        "feature_set": feat_set,
                        "model": model_name,
                        "test_subject": test_s,
                        **metrics,
                    })
                    del clf
                del X_train, X_test
                gc.collect()

            sub = pd.DataFrame([r for r in raw_rows if r["win_size"] == win_size and r["feature_set"] == feat_set])
            for m_name, grp in sub.groupby("model"):
                print(f"[DONE] W={win_size} | {feat_set:11s} | {m_name:12s} | mean Macro-F1={grp['macro_f1'].mean():.4f} ± {grp['macro_f1'].std():.4f}")

        del cache
        gc.collect()

    res_df = pd.DataFrame(raw_rows)
    raw_csv = args.out_dir / "ablation_raw.csv"
    res_df.to_csv(raw_csv, index=False)

    summary = (
        res_df.groupby(["win_size", "feature_set", "model"], as_index=False)[["macro_f1", "trial_acc", "balanced_acc"]]
        .agg(["mean", "std"])
    )
    summary.columns = ["_".join(col).strip("_") for col in summary.columns.values]
    summary = summary.sort_values("macro_f1_mean", ascending=False)
    summary_csv = args.out_dir / "ablation_summary.csv"
    summary.to_csv(summary_csv, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, model_name in zip(axes, ["RandomForest", "ExtraTrees"]):
        sub = res_df[res_df["model"] == model_name]
        piv_m = sub.pivot_table(index="feature_set", columns="win_size", values="macro_f1", aggfunc="mean") * 100
        piv_s = sub.pivot_table(index="feature_set", columns="win_size", values="macro_f1", aggfunc="std") * 100
        piv_m = piv_m.reindex(FEATURE_SETS)
        piv_s = piv_s.reindex(FEATURE_SETS)
        piv_m.plot(kind="bar", yerr=piv_s, capsize=3, ax=ax, rot=0)
        ax.set_title(f"{model_name} (n_train=39, max_depth={args.max_depth})")
        ax.set_xlabel("Feature Set")
        ax.set_ylabel("Macro-F1 (%)")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend(title="Window (samples)")
    plt.suptitle("M4 (GAP-002): Feature Set & Window Size Ablation (Macro-F1)")
    plt.tight_layout()
    plot_path = args.out_dir / "m4_feature_window_ablation.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()

    manifest = {
        "milestone": "M4 (GAP-002) - Feature & Window Ablation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "primary_metric": "macro_f1",
        "outer_test_subjects": OUTER_TEST_SUBJECTS,
        "window_sizes": WINDOW_SIZES,
        "step_size": STEP_SIZE,
        "feature_sets": FEATURE_SETS,
        "n_jobs": args.n_jobs,
        "max_depth": args.max_depth,
        "boundaries_sha256": sha256_file(boundaries_csv),
        "raw_csv": str(raw_csv),
        "summary_csv": str(summary_csv),
        "plot_path": str(plot_path),
    }
    manifest_path = args.out_dir / "ablation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== M4 SUMMARY (Sorted by Macro-F1 Mean) ===")
    print(summary.to_string(index=False))
    print(f"\nSaved plot     : {plot_path}")
    print(f"Saved manifest : {manifest_path}")


if __name__ == "__main__":
    main()
