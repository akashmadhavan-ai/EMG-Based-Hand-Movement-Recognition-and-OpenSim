import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix
)


# ============================================================
# ML-05: BASELINE MACHINE LEARNING MODELS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Import PhysioWorld-style audit wrapper from src/03_audit
sys.path.insert(0, str(PROJECT_ROOT / "src" / "03_audit"))
from audit_manifest import assert_no_subject_leakage, write_manifest  # type: ignore[import-not-found]

DATASET_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "ninapro_db2_emg_ml_dataset.csv"
)

FOLD_PATH = (
    PROJECT_ROOT
    / "ml"
    / "04_cross_validation"
    / "loso_fold_assignments.csv"
)

OUTPUT_DIR = Path(__file__).resolve().parent

METRICS_PATH = OUTPUT_DIR / "baseline_model_fold_metrics.csv"
SUMMARY_PATH = OUTPUT_DIR / "baseline_model_summary.csv"
PREDICTIONS_PATH = OUTPUT_DIR / "baseline_model_predictions.csv"
CONFUSION_PATH = OUTPUT_DIR / "baseline_confusion_matrices.csv"


TARGET = "movement"

METADATA = [
    "subject",
    "movement",
    "repetition"
]

FEATURE_SETS = {
    "RMS_ONLY": [
        f"CH{i}_RMS" for i in range(1, 13)
    ],

    "MAV_ONLY": [
        f"CH{i}_MAV" for i in range(1, 13)
    ],

    "RMS_MAV_COMBINED": [
        feature
        for i in range(1, 13)
        for feature in (f"CH{i}_RMS", f"CH{i}_MAV")
    ]
}


# ============================================================
# MODEL DEFINITIONS
# ============================================================

def create_models():

    return {

        "DUMMY": DummyClassifier(
            strategy="most_frequent"
        ),

        "LOGISTIC_REGRESSION": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=2000,
                random_state=42
            ))
        ]),

        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(
                n_neighbors=5
            ))
        ]),

        "SVM_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale"
            ))
        ]),

        "RANDOM_FOREST": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        )
    }


# ============================================================
# VALIDATION
# ============================================================

def validate_inputs(df, folds):

    expected_subjects = ["S1", "S2", "S3", "S4", "S5"]

    if len(df) != 510:
        raise ValueError("Expected 510 dataset records")

    if sorted(df["subject"].unique()) != expected_subjects:
        raise ValueError("Unexpected subject configuration")

    if len(folds) != 2550:
        raise ValueError("Expected 2550 fold assignments")

    for feature_set, features in FEATURE_SETS.items():

        missing = set(features) - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing features in {feature_set}: {missing}"
            )

    if df[METADATA].isnull().any().any():
        raise ValueError("Missing metadata values")

    if df[list(sum(FEATURE_SETS.values(), []))].isnull().any().any():
        raise ValueError("Missing feature values")

    if not np.isfinite(
        df[list(sum(FEATURE_SETS.values(), []))].to_numpy()
    ).all():
        raise ValueError("Non-finite feature values")

    print("[PASS] Dataset and feature validation")
    print("[PASS] LOSO fold assignment validation")


# ============================================================
# MAIN TRAINING PROCESS
# ============================================================

def main():

    print("=" * 65)
    print("ML-05: BASELINE MACHINE LEARNING MODEL EVALUATION")
    print("=" * 65)

    df = pd.read_csv(DATASET_PATH)
    folds = pd.read_csv(FOLD_PATH)

    validate_inputs(df, folds)

    fold_metrics = []
    predictions = []
    confusion_records = []

    total_evaluations = 0

    for feature_set_name, feature_columns in FEATURE_SETS.items():

        print(f"\nFEATURE SET: {feature_set_name}")

        for model_name in create_models():

            print(f"\nModel: {model_name}")

            for fold_number in range(1, 6):

                fold_assignments = folds[
                    folds["fold"] == fold_number
                ]

                train_keys = fold_assignments[
                    fold_assignments["split"] == "TRAIN"
                ][METADATA]

                test_keys = fold_assignments[
                    fold_assignments["split"] == "TEST"
                ][METADATA]

                train_df = df.merge(
                    train_keys,
                    on=METADATA,
                    how="inner",
                    validate="one_to_one"
                )

                test_df = df.merge(
                    test_keys,
                    on=METADATA,
                    how="inner",
                    validate="one_to_one"
                )

                if len(train_df) != 408 or len(test_df) != 102:
                    raise ValueError(
                        f"Invalid data size in fold {fold_number}"
                    )

                # Guarded evaluation: verify that no subjects overlap.
                assert_no_subject_leakage(
                    train_df["subject"],
                    test_df["subject"]
                )

                X_train = train_df[feature_columns]
                y_train = train_df[TARGET]

                X_test = test_df[feature_columns]
                y_test = test_df[TARGET]

                # Fresh model for every fold.
                model = create_models()[model_name]

                # Scaling is fitted only on training data
                # because it is inside the sklearn Pipeline.
                model.fit(X_train, y_train)

                y_pred = model.predict(X_test)

                accuracy = accuracy_score(y_test, y_pred)

                balanced_accuracy = balanced_accuracy_score(
                    y_test, y_pred
                )

                macro_f1 = f1_score(
                    y_test,
                    y_pred,
                    average="macro",
                    zero_division=0
                )

                fold_metrics.append({

                    "feature_set": feature_set_name,
                    "model": model_name,
                    "fold": fold_number,
                    "test_subject": test_df["subject"].iloc[0],
                    "training_trials": len(train_df),
                    "testing_trials": len(test_df),
                    "feature_count": len(feature_columns),
                    "accuracy": accuracy,
                    "balanced_accuracy": balanced_accuracy,
                    "macro_f1": macro_f1

                })

                # Save individual predictions.
                for index, (_, row) in enumerate(test_df.iterrows()):

                    predictions.append({

                        "feature_set": feature_set_name,
                        "model": model_name,
                        "fold": fold_number,
                        "subject": row["subject"],
                        "movement_actual": int(y_test.iloc[index]),
                        "movement_predicted": int(y_pred[index]),
                        "correct": bool(
                            y_test.iloc[index] == y_pred[index]
                        )

                    })

                # Save fold-level confusion matrix.
                cm = confusion_matrix(
                    y_test,
                    y_pred,
                    labels=list(range(1, 18))
                )

                for actual_index, actual_class in enumerate(
                    range(1, 18)
                ):

                    for predicted_index, predicted_class in enumerate(
                        range(1, 18)
                    ):

                        confusion_records.append({

                            "feature_set": feature_set_name,
                            "model": model_name,
                            "fold": fold_number,
                            "actual_movement": actual_class,
                            "predicted_movement": predicted_class,
                            "count": int(
                                cm[actual_index, predicted_index]
                            )

                        })

                total_evaluations += 1

                print(
                    f"  Fold {fold_number} | "
                    f"Subject {test_df['subject'].iloc[0]} | "
                    f"Accuracy: {accuracy:.4f} | "
                    f"Balanced Accuracy: {balanced_accuracy:.4f} | "
                    f"Macro F1: {macro_f1:.4f}"
                )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    metrics_df = pd.DataFrame(fold_metrics)

    predictions_df = pd.DataFrame(predictions)

    confusion_df = pd.DataFrame(confusion_records)

    summary_df = (
        metrics_df
        .groupby(["feature_set", "model"])
        .agg(
            mean_accuracy=("accuracy", "mean"),
            std_accuracy=("accuracy", "std"),
            mean_balanced_accuracy=("balanced_accuracy", "mean"),
            std_balanced_accuracy=("balanced_accuracy", "std"),
            mean_macro_f1=("macro_f1", "mean"),
            std_macro_f1=("macro_f1", "std")
        )
        .reset_index()
    )

    metrics_df.to_csv(METRICS_PATH, index=False)

    predictions_df.to_csv(
        PREDICTIONS_PATH,
        index=False
    )

    confusion_df.to_csv(
        CONFUSION_PATH,
        index=False
    )

    summary_df.to_csv(
        SUMMARY_PATH,
        index=False
    )

    # ========================================================
    # VALIDATION
    # ========================================================

    print("\n" + "=" * 65)
    print("FINAL VALIDATION")
    print("=" * 65)

    checks = [

        ("75 model evaluations", total_evaluations == 75),

        ("75 fold metric records", len(metrics_df) == 75),

        ("7650 prediction records", len(predictions_df) == 7650),

        ("75 confusion matrices", confusion_df["fold"].nunique() == 5
         and confusion_df.groupby(
             ["feature_set", "model", "fold"]
         ).ngroups == 75),

        ("15 model-feature combinations", len(summary_df) == 15),

        ("No missing metric values", not metrics_df.isnull().any().any()),

        ("Metrics within valid range",
         metrics_df[
             ["accuracy", "balanced_accuracy", "macro_f1"]
         ].apply(
             lambda col: col.between(0, 1).all()
         ).all()),

        ("All 17 classes evaluated",
         predictions_df["movement_actual"].nunique() == 17),

    ]

    for description, passed in checks:

        print(
            f"[{'PASS' if passed else 'FAIL'}] {description}"
        )

    if not all(passed for _, passed in checks):
        raise RuntimeError("ML-05 validation failed")

    print("\n========== MODEL SUMMARY ==========")

    print(
        summary_df.sort_values(
            "mean_macro_f1",
            ascending=False
        ).to_string(index=False)
    )

    print("\n========== OUTPUT FILES ==========")

    print(METRICS_PATH)
    print(SUMMARY_PATH)
    print(PREDICTIONS_PATH)
    print(CONFUSION_PATH)

    # ========================================================
    # PROVENANCE MANIFEST (SHA-256)
    # ========================================================

    best_row = summary_df.sort_values(
        "mean_macro_f1",
        ascending=False
    ).iloc[0]

    manifest_path = write_manifest(
        spec_path=PROJECT_ROOT / "configs" / "myoaudit_spec.json",
        input_data_path=DATASET_PATH,
        output_mot_path=SUMMARY_PATH,
        metrics={
            "best_feature_set": best_row["feature_set"],
            "best_model": best_row["model"],
            "mean_accuracy": float(best_row["mean_accuracy"]),
            "mean_balanced_accuracy": float(best_row["mean_balanced_accuracy"]),
            "mean_macro_f1": float(best_row["mean_macro_f1"]),
        },
        manifest_out=PROJECT_ROOT / "results" / "myoaudit_manifest.json",
    )

    print(f"\nAudit manifest written to: {manifest_path}")
    print("\nML-05 RESULT: SUCCESS")


if __name__ == "__main__":
    main()