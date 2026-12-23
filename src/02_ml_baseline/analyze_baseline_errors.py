from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "ml"
    / "05_baseline_models"
    / "baseline_model_predictions.csv"
)

OUTPUT_DIR = Path(__file__).resolve().parent

SUBJECT_OUTPUT = OUTPUT_DIR / "subject_performance.csv"
CLASS_OUTPUT = OUTPUT_DIR / "movement_class_performance.csv"
CONFUSION_OUTPUT = OUTPUT_DIR / "aggregated_confusion_matrices.csv"
SUMMARY_OUTPUT = OUTPUT_DIR / "error_analysis_summary.csv"

MOVEMENTS = list(range(1, 18))


def main():

    print("=" * 60)
    print("ML-06: BASELINE MODEL ERROR ANALYSIS")
    print("=" * 60)

    df = pd.read_csv(INPUT_PATH)

    required = [
        "feature_set",
        "model",
        "fold",
        "subject",
        "movement_actual",
        "movement_predicted",
        "correct"
    ]

    if not set(required).issubset(df.columns):
        raise ValueError("Prediction dataset has missing columns")

    if len(df) != 7650:
        raise ValueError("Expected 7650 prediction records")

    subject_results = []
    class_results = []
    confusion_results = []
    summary_results = []

    configurations = df[
        ["feature_set", "model"]
    ].drop_duplicates()

    for _, config in configurations.iterrows():

        feature_set = config["feature_set"]
        model = config["model"]

        subset = df[
            (df["feature_set"] == feature_set)
            & (df["model"] == model)
        ]

        # ----------------------------------------------------
        # SUBJECT PERFORMANCE
        # ----------------------------------------------------

        for subject, group in subset.groupby("subject"):

            actual = group["movement_actual"]
            predicted = group["movement_predicted"]

            cm = confusion_matrix(
                actual,
                predicted,
                labels=MOVEMENTS
            )

            subject_results.append({

                "feature_set": feature_set,
                "model": model,
                "subject": subject,
                "accuracy": group["correct"].mean(),
                "correct_predictions": int(group["correct"].sum()),
                "total_predictions": len(group)

            })

            # ------------------------------------------------
            # CLASS PERFORMANCE
            # ------------------------------------------------

            report = classification_report(
                actual,
                predicted,
                labels=MOVEMENTS,
                output_dict=True,
                zero_division=0
            )

            for movement in MOVEMENTS:

                metrics = report[str(movement)]

                class_results.append({

                    "feature_set": feature_set,
                    "model": model,
                    "subject": subject,
                    "movement": movement,
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1_score": metrics["f1-score"],
                    "support": metrics["support"]

                })

            # ------------------------------------------------
            # CONFUSION MATRIX
            # ------------------------------------------------

            for i, actual_class in enumerate(MOVEMENTS):

                for j, predicted_class in enumerate(MOVEMENTS):

                    confusion_results.append({

                        "feature_set": feature_set,
                        "model": model,
                        "subject": subject,
                        "actual_movement": actual_class,
                        "predicted_movement": predicted_class,
                        "count": int(cm[i, j])

                    })

        # ----------------------------------------------------
        # OVERALL SUMMARY
        # ----------------------------------------------------

        class_subset = pd.DataFrame(class_results)

        selected = class_subset[
            (class_subset["feature_set"] == feature_set)
            & (class_subset["model"] == model)
        ]

        summary_results.append({

            "feature_set": feature_set,
            "model": model,
            "mean_subject_accuracy":
                subset.groupby("subject")["correct"].mean().mean(),
            "mean_class_f1":
                selected["f1_score"].mean(),
            "mean_class_recall":
                selected["recall"].mean()

        })

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    subject_df = pd.DataFrame(subject_results)
    class_df = pd.DataFrame(class_results)
    confusion_df = pd.DataFrame(confusion_results)
    summary_df = pd.DataFrame(summary_results)

    subject_df.to_csv(SUBJECT_OUTPUT, index=False)
    class_df.to_csv(CLASS_OUTPUT, index=False)
    confusion_df.to_csv(CONFUSION_OUTPUT, index=False)
    summary_df.to_csv(SUMMARY_OUTPUT, index=False)

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    checks = [

        ("15 model-feature combinations",
         len(summary_df) == 15),

        ("75 subject performance records",
         len(subject_df) == 75),

        ("1275 movement-class records",
         len(class_df) == 1275),

        ("21675 confusion matrix records",
         len(confusion_df) == 21675),

        ("No missing subject metrics",
         not subject_df.isnull().any().any()),

        ("No missing class metrics",
         not class_df.isnull().any().any()),

        ("All 17 movement classes represented",
         class_df["movement"].nunique() == 17)

    ]

    print("\n========== VALIDATION ==========")

    for description, passed in checks:
        print(f"[{'PASS' if passed else 'FAIL'}] {description}")

    if not all(passed for _, passed in checks):
        raise RuntimeError("Error analysis validation failed")

    print("\n========== SUBJECT PERFORMANCE ==========")

    print(
        subject_df[
            subject_df["model"] == "RANDOM_FOREST"
        ].to_string(index=False)
    )

    print("\n========== MODEL SUMMARY ==========")

    print(
        summary_df.sort_values(
            "mean_class_f1",
            ascending=False
        ).to_string(index=False)
    )

    print("\n========== OUTPUT FILES ==========")

    print(SUBJECT_OUTPUT)
    print(CLASS_OUTPUT)
    print(CONFUSION_OUTPUT)
    print(SUMMARY_OUTPUT)

    print("\nML-06 RESULT: SUCCESS")


if __name__ == "__main__":
    main()