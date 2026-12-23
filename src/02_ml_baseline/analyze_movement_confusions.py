from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT / "ml" / "06_error_analysis"
    / "aggregated_confusion_matrices.csv"
)

OUTPUT = Path(__file__).resolve().parent

df = pd.read_csv(INPUT)

MODEL = "RANDOM_FOREST"

FEATURE_SETS = [
    "RMS_ONLY",
    "MAV_ONLY",
    "RMS_MAV_COMBINED"
]

for feature_set in FEATURE_SETS:

    data = df[
        (df["model"] == MODEL)
        & (df["feature_set"] == feature_set)
    ]

    matrix = data.pivot_table(
        index="actual_movement",
        columns="predicted_movement",
        values="count",
        aggfunc="sum",
        fill_value=0
    ).reindex(
        index=range(1, 18),
        columns=range(1, 18),
        fill_value=0
    )

    cm = matrix.to_numpy()

    true_positive = np.diag(cm)
    actual_total = cm.sum(axis=1)
    predicted_total = cm.sum(axis=0)

    recall = true_positive / actual_total

    precision = np.divide(
        true_positive,
        predicted_total,
        out=np.zeros(17, dtype=float),
        where=predicted_total != 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(17, dtype=float),
        where=(precision + recall) != 0
    )

    results = pd.DataFrame({
        "movement": range(1, 18),
        "recall": recall,
        "precision": precision,
        "f1_score": f1
    })

    results.to_csv(
        OUTPUT / f"{feature_set}_movement_performance.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print(f"FEATURE SET: {feature_set}")
    print("=" * 60)

    print("\nBEST 5 MOVEMENTS:")
    print(
        results.nlargest(5, "f1_score").to_string(index=False)
    )

    print("\nWORST 5 MOVEMENTS:")
    print(
        results.nsmallest(5, "f1_score").to_string(index=False)
    )

    # Most common incorrect predictions
    errors = []

    for actual in range(1, 18):
        for predicted in range(1, 18):

            if actual != predicted and cm[actual - 1, predicted - 1] > 0:

                errors.append({
                    "actual_movement": actual,
                    "predicted_movement": predicted,
                    "error_count": int(cm[actual - 1, predicted - 1])
                })

    errors_df = pd.DataFrame(errors)

    print("\nTOP 10 CONFUSION PAIRS:")
    print(
        errors_df.nlargest(10, "error_count").to_string(index=False)
    )


print("\nML-06.1 ANALYSIS COMPLETED")