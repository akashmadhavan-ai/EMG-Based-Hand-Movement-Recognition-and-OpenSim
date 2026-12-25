"""
MyoAudit — Phase 1: PhysioWorld-style Zero-Leakage LOSO Audit Gate
-----------------------------------------------------------------
Runs on the existing NinaPro DB2 trial-level dataset:
  datasets/processed/ninapro_db2_emg_ml_dataset_v1.csv

Enforces:
  1. Subject-disjoint Leave-One-Subject-Out (LOSO): S_train ∩ S_test = ∅
  2. Train-fold-only Z-score scaling (no test leakage)
  3. Macro-F1, Accuracy, Wilson 95% CI, and worst-class recall (M3, M4, M5, M8)
  4. Channel-shuffle negative control (must drop near chance ≈ 1/17 ≈ 5.88%)
  5. Reproducible result_manifest.json export
"""

import argparse
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.preprocessing import StandardScaler


HARD_CLASSES = [3, 4, 5, 8]
DEFAULT_SEED = 42


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for binomial proportion k/n (Wilson, 1927)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2.0 * n)) / denom
    half_width = (
        z * math.sqrt((p * (1.0 - p) / n) + (z**2) / (4.0 * n**2))
    ) / denom
    return (max(0.0, center - half_width), min(1.0, center + half_width))


def detect_columns(df: pd.DataFrame) -> tuple[str, str, list[str]]:
    """Auto-detect subject, target movement, and RMS/MAV feature columns."""
    subj_candidates = ["subject", "subject_id", "Subject"]
    label_candidates = ["movement", "stimulus", "label", "restimulus"]

    subject_col = next((c for c in subj_candidates if c in df.columns), None)
    label_col = next((c for c in label_candidates if c in df.columns), None)

    if subject_col is None or label_col is None:
        raise ValueError(
            f"Could not detect subject/label columns. Found columns: {list(df.columns)}"
        )

    feature_cols = [
        c for c in df.columns if c.startswith(("RMS_", "MAV_")) or "CH" in c
    ]
    if not feature_cols:
        exclude = {subject_col, label_col, "repetition", "rerepetition", "trial"}
        feature_cols = [
            c for c in df.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
        ]

    return subject_col, label_col, feature_cols


def run_loso_audit(
    csv_path: Path,
    output_dir: Path,
    seed: int = DEFAULT_SEED,
    n_estimators: int = 300,
) -> dict:
    df = pd.read_csv(csv_path)
    subject_col, label_col, feature_cols = detect_columns(df)

    subjects = sorted(df[subject_col].unique().tolist())
    classes = sorted(df[label_col].unique().tolist())
    n_classes = len(classes)
    chance_level = 1.0 / n_classes

    rng = np.random.default_rng(seed)

    all_y_true = []
    all_y_pred = []
    all_y_pred_shuffled = []
    fold_records = []

    for test_subject in subjects:
        train_mask = df[subject_col] != test_subject
        test_mask = df[subject_col] == test_subject

        train_subjects = set(df.loc[train_mask, subject_col].unique())
        test_subjects = set(df.loc[test_mask, subject_col].unique())

        # --- PhysioWorld Contract 1: Zero Subject Overlap ---
        overlap = train_subjects.intersection(test_subjects)
        assert len(overlap) == 0, f"DATA LEAKAGE DETECTED! Overlapping subjects: {overlap}"

        X_train = df.loc[train_mask, feature_cols].to_numpy(dtype=np.float64)
        y_train = df.loc[train_mask, label_col].to_numpy()
        X_test = df.loc[test_mask, feature_cols].to_numpy(dtype=np.float64)
        y_test = df.loc[test_mask, label_col].to_numpy()

        # --- PhysioWorld Contract 2: Train-Only Z-Score Scaling ---
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Baseline Random Forest matching existing pipeline (n_estimators=300)
        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=seed,
            n_jobs=-1,
        )
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)

        # --- PhysioWorld Contract 3: Channel-Shuffle Negative Control ---
        perm = rng.permutation(X_test_scaled.shape[1])
        X_test_shuffled = X_test_scaled[:, perm]
        y_pred_shuffled = clf.predict(X_test_shuffled)

        fold_acc = float(accuracy_score(y_test, y_pred))
        fold_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        fold_shuf_acc = float(accuracy_score(y_test, y_pred_shuffled))

        fold_records.append({
            "test_subject": str(test_subject),
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "accuracy": round(fold_acc, 4),
            "macro_f1": round(fold_f1, 4),
            "shuffled_control_accuracy": round(fold_shuf_acc, 4),
        })

        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(y_pred.tolist())
        all_y_pred_shuffled.extend(y_pred_shuffled.tolist())

    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)
    all_y_pred_shuffled = np.array(all_y_pred_shuffled)

    n_total = len(all_y_true)
    n_correct = int(np.sum(all_y_true == all_y_pred))
    overall_acc = float(accuracy_score(all_y_true, all_y_pred))
    overall_f1 = float(f1_score(all_y_true, all_y_pred, average="macro", zero_division=0))
    shuf_acc = float(accuracy_score(all_y_true, all_y_pred_shuffled))
    ci_low, ci_high = wilson_ci(n_correct, n_total, z=1.96)

    per_class_recalls = recall_score(
        all_y_true, all_y_pred, labels=classes, average=None, zero_division=0
    )
    class_recall_map = {
        int(c): round(float(r), 4) for c, r in zip(classes, per_class_recalls)
    }
    hard_class_recalls = {
        f"M{c}": class_recall_map.get(c, None) for c in HARD_CLASSES if c in class_recall_map
    }

    # Negative control passes if shuffled accuracy drops below chance + 10%
    neg_control_passed = shuf_acc < (chance_level + 0.10)

    manifest = {
        "project": "MyoAudit",
        "phase": "Phase 1 - Baseline LOSO Audit (Random Forest + Train-Only Z-Score)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "input_dataset": {
            "path": str(csv_path),
            "sha256": sha256_file(csv_path),
            "n_rows": int(len(df)),
            "n_subjects": len(subjects),
            "n_classes": n_classes,
            "n_features": len(feature_cols),
            "subject_column": subject_col,
            "label_column": label_col,
        },
        "protocol": {
            "split_strategy": "Leave-One-Subject-Out (LOSO)",
            "zero_leakage_assertion": "PASSED",
            "scaling": "StandardScaler fit strictly on training subjects per fold",
            "model": f"RandomForestClassifier(n_estimators={n_estimators}, random_state={seed})",
            "seed": seed,
        },
        "metrics": {
            "overall_accuracy": round(overall_acc, 4),
            "wilson_95_ci": [round(ci_low, 4), round(ci_high, 4)],
            "overall_macro_f1": round(overall_f1, 4),
            "chance_level": round(chance_level, 4),
            "channel_shuffle_control_accuracy": round(shuf_acc, 4),
            "negative_control_passed": bool(neg_control_passed),
            "hard_class_recalls": hard_class_recalls,
            "per_class_recall": {f"M{k}": v for k, v in class_recall_map.items()},
        },
        "folds": fold_records,
        "evidence_bucket": "offline_predictive_validation",
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "result_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("=" * 60)
    print("MyoAudit Phase 1 — LOSO Audit Complete")
    print("=" * 60)
    print(f"Dataset          : {csv_path} ({len(df)} trials, {len(subjects)} subjects, {len(feature_cols)} features)")
    print(f"Zero-Leakage     : PASSED (S_train ∩ S_test = ∅)")
    print(f"Accuracy (LOSO)  : {overall_acc*100:.2f}%  (Wilson 95% CI: [{ci_low*100:.2f}%, {ci_high*100:.2f}%])")
    print(f"Macro-F1 (LOSO)  : {overall_f1*100:.2f}%")
    print(f"Hard Classes     : {hard_class_recalls}")
    print(f"Shuffle Control  : {shuf_acc*100:.2f}%  (chance = {chance_level*100:.2f}%) -> {'PASSED' if neg_control_passed else 'WARNING'}")
    print(f"Manifest saved   : {manifest_path}")
    print("=" * 60)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="MyoAudit Phase 1 LOSO Audit Gate")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("datasets/processed/ninapro_db2_emg_ml_dataset_v1.csv"),
        help="Path to NinaPro DB2 processed ML CSV.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/myoaudit_phase1"),
        help="Output directory for result_manifest.json.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    run_loso_audit(csv_path=args.csv, output_dir=args.out, seed=args.seed)


if __name__ == "__main__":
    main()