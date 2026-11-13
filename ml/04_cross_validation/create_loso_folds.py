from pathlib import Path
import pandas as pd

# ============================================================
# ML-04: LOSO CROSS-VALIDATION FOLD GENERATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "ninapro_db2_emg_ml_dataset.csv"
)

OUTPUT_DIR = Path(__file__).resolve().parent

ASSIGNMENT_OUTPUT = OUTPUT_DIR / "loso_fold_assignments.csv"
SUMMARY_OUTPUT = OUTPUT_DIR / "loso_fold_summary.csv"

SUBJECT_COLUMN = "subject"

EXPECTED_SUBJECTS = ["S1", "S2", "S3", "S4", "S5"]

METADATA_COLUMNS = ["subject", "movement", "repetition"]


def validate_dataset(df):

    required_columns = METADATA_COLUMNS

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    if len(df) != 510:
        raise ValueError(f"Expected 510 trials, found {len(df)}")

    subjects = sorted(df[SUBJECT_COLUMN].unique())

    if subjects != EXPECTED_SUBJECTS:
        raise ValueError(f"Unexpected subjects: {subjects}")

    if df.duplicated(
        subset=["subject", "movement", "repetition"]
    ).any():
        raise ValueError("Duplicate subject-movement-repetition records")

    if df[METADATA_COLUMNS].isnull().any().any():
        raise ValueError("Missing metadata values")

    if df.groupby("subject").size().to_dict() != {
        subject: 102 for subject in EXPECTED_SUBJECTS
    }:
        raise ValueError("Each subject must contain 102 trials")

    print("[PASS] Dataset validation")


def create_loso_folds(df):

    assignments = []
    summaries = []

    for fold_number, test_subject in enumerate(
        EXPECTED_SUBJECTS, start=1
    ):

        train_subjects = [
            subject
            for subject in EXPECTED_SUBJECTS
            if subject != test_subject
        ]

        train_df = df[df[SUBJECT_COLUMN].isin(train_subjects)]
        test_df = df[df[SUBJECT_COLUMN] == test_subject]

        # Record training assignments
        for _, row in train_df.iterrows():

            assignments.append({
                "fold": fold_number,
                "subject": row["subject"],
                "movement": row["movement"],
                "repetition": row["repetition"],
                "split": "TRAIN"
            })

        # Record testing assignments
        for _, row in test_df.iterrows():

            assignments.append({
                "fold": fold_number,
                "subject": row["subject"],
                "movement": row["movement"],
                "repetition": row["repetition"],
                "split": "TEST"
            })

        summaries.append({
            "fold": fold_number,
            "training_subjects": ",".join(train_subjects),
            "test_subject": test_subject,
            "training_trials": len(train_df),
            "testing_trials": len(test_df),
            "total_trials": len(train_df) + len(test_df)
        })

    return pd.DataFrame(assignments), pd.DataFrame(summaries)


def validate_folds(assignments, summary):

    checks = []

    checks.append(
        ("Five folds generated", len(summary) == 5)
    )

    checks.append(
        ("2550 fold assignments", len(assignments) == 2550)
    )

    for fold in range(1, 6):

        fold_df = assignments[assignments["fold"] == fold]

        train_df = fold_df[fold_df["split"] == "TRAIN"]
        test_df = fold_df[fold_df["split"] == "TEST"]

        test_subjects = test_df["subject"].unique()
        train_subjects = train_df["subject"].unique()

        checks.append((
            f"Fold {fold}: 408 training trials",
            len(train_df) == 408
        ))

        checks.append((
            f"Fold {fold}: 102 testing trials",
            len(test_df) == 102
        ))

        checks.append((
            f"Fold {fold}: exactly one test subject",
            len(test_subjects) == 1
        ))

        checks.append((
            f"Fold {fold}: no subject overlap",
            len(set(train_subjects) & set(test_subjects)) == 0
        ))

        checks.append((
            f"Fold {fold}: all 17 movements in test set",
            test_df["movement"].nunique() == 17
        ))

    for description, passed in checks:

        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {description}")

    if not all(passed for _, passed in checks):
        raise RuntimeError("LOSO fold validation failed")

    print(f"\nAll {len(checks)} validation checks passed.")


def main():

    print("=" * 60)
    print("ML-04: LOSO CROSS-VALIDATION FOLD GENERATION")
    print("=" * 60)

    print(f"Dataset: {DATASET_PATH}")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    df = pd.read_csv(DATASET_PATH)

    validate_dataset(df)

    assignments, summary = create_loso_folds(df)

    validate_folds(assignments, summary)

    assignments.to_csv(ASSIGNMENT_OUTPUT, index=False)
    summary.to_csv(SUMMARY_OUTPUT, index=False)

    print("\n========== FOLD SUMMARY ==========")
    print(summary.to_string(index=False))

    print("\n========== OUTPUT FILES ==========")
    print(ASSIGNMENT_OUTPUT)
    print(SUMMARY_OUTPUT)

    print("\nML-04 RESULT: SUCCESS")


if __name__ == "__main__":
    main()