from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_DIR
    / "results"
    / "CSV"
    / "multisubject_emg_trial_features.csv"
)

REPORT_DIR = (
    PROJECT_DIR
    / "results"
    / "TXT"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = (
    REPORT_DIR / "ml_trial_dataset_inspection.txt"
)


# ============================================================
# 2. LOAD DATA
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

report = []

def log(message=""):
    print(message)
    report.append(str(message))


log("=" * 65)
log("NINAPRO DB2 - ML TRIAL DATASET INSPECTION")
log("=" * 65)

log(f"File: {INPUT_FILE}")
log(f"Rows: {len(df)}")
log(f"Columns: {len(df.columns)}")


# ============================================================
# 3. COLUMN INFORMATION
# ============================================================

log("\n1. COLUMN NAMES AND DATA TYPES")

for column in df.columns:

    log(
        f"{column}: {df[column].dtype}"
    )


# ============================================================
# 4. SAMPLE RECORDS
# ============================================================

log("\n2. FIRST FIVE RECORDS")

log(df.head().to_string(index=False))


# ============================================================
# 5. MISSING VALUES
# ============================================================

log("\n3. MISSING VALUES")

missing = df.isna().sum()

log(missing.to_string())


# ============================================================
# 6. NUMERIC FEATURE VALIDATION
# ============================================================

log("\n4. NUMERIC COLUMN SUMMARY")

log(
    df.describe(include="all").to_string()
)


# ============================================================
# 7. IDENTIFY LIKELY IDENTIFIER COLUMNS
# ============================================================

log("\n5. POSSIBLE IDENTIFIER COLUMNS")

for column in df.columns:

    name = column.lower()

    if any(
        term in name
        for term in [
            "subject",
            "movement",
            "repetition",
            "trial",
            "channel"
        ]
    ):

        log(
            f"\nColumn: {column}"
        )

        log(
            f"Unique values: {df[column].nunique()}"
        )

        log(
            f"Examples: "
            f"{df[column].drop_duplicates().head(20).tolist()}"
        )


# ============================================================
# 8. POSSIBLE TRIAL IDENTIFIER CHECK
# ============================================================

log("\n6. TRIAL IDENTIFIER CANDIDATES")

candidate_columns = [
    column
    for column in df.columns
    if any(
        term in column.lower()
        for term in [
            "subject",
            "movement",
            "repetition",
            "trial"
        ]
    )
]

log(
    f"Candidate columns: {candidate_columns}"
)

if len(candidate_columns) >= 3:

    log("\nCandidate grouping analysis:")

    grouped = (
        df.groupby(candidate_columns, dropna=False)
        .size()
        .reset_index(name="records")
    )

    log(
        f"Number of groups: {len(grouped)}"
    )

    log(
        f"Records per group:\n"
        f"{grouped['records'].value_counts().to_string()}"
    )


# ============================================================
# 9. DUPLICATE RECORD CHECK
# ============================================================

log("\n7. DUPLICATE RECORD CHECK")

log(
    f"Exact duplicate rows: {df.duplicated().sum()}"
)


# ============================================================
# 10. EXPECTED DATASET CHECKS
# ============================================================

log("\n8. EXPECTED DATASET DIMENSIONS")

for column in df.columns:

    if any(
        term in column.lower()
        for term in [
            "subject",
            "movement",
            "repetition",
            "channel"
        ]
    ):

        log(
            f"{column}: {df[column].nunique()} unique values"
        )


# ============================================================
# 11. SAVE REPORT
# ============================================================

REPORT_FILE.write_text(
    "\n".join(report),
    encoding="utf-8"
)

log(f"\nReport saved: {REPORT_FILE}")

print("\nINSPECTION COMPLETED.")