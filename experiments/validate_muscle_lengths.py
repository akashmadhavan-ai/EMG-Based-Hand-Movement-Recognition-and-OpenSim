import pandas as pd
import numpy as np
from pathlib import Path

# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_DIR / "results" / "muscle_lengths.csv"

OUTPUT_DIR = PROJECT_DIR / "results"

REPORT_FILE = OUTPUT_DIR / "validation_report.txt"

# ==================================================
# 2. LOAD DATA
# ==================================================

print("\n" + "=" * 55)
print("       OPENSIM MUSCLE LENGTH VALIDATION")
print("=" * 55)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input CSV not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

print("\n[1] DATASET INFORMATION")

print("Input file:", INPUT_FILE)
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Missing values:", df.isnull().sum().sum())

# ==================================================
# 3. CHECK REQUIRED COLUMNS
# ==================================================

print("\n[2] REQUIRED COLUMN VALIDATION")

required_columns = [
    "elbow_angle_deg",
    "BIClong_length_m",
    "BICshort_length_m",
    "TRIlong_length_m",
    "TRIlat_length_m",
    "BRA_length_m"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

print("Required columns: PASS")

# ==================================================
# 4. CHECK DATA COMPLETENESS
# ==================================================

print("\n[3] DATA COMPLETENESS")

missing_values = df[required_columns].isnull().sum()

for column, count in missing_values.items():
    status = "PASS" if count == 0 else "FAIL"
    print(f"{column}: {status} ({count} missing)")

# ==================================================
# 5. CHECK ELBOW ANGLES
# ==================================================

print("\n[4] ELBOW ANGLE VALIDATION")

expected_angles = [0, 30, 60, 90, 120]

actual_angles = df["elbow_angle_deg"].tolist()

angles_valid = actual_angles == expected_angles

print("Expected angles:", expected_angles)
print("Actual angles:", actual_angles)
print("Angle sequence:", "PASS" if angles_valid else "FAIL")

# ==================================================
# 6. CHECK MUSCLE LENGTHS
# ==================================================

print("\n[5] MUSCLE LENGTH VALIDATION")

muscle_columns = [
    col for col in required_columns
    if col.endswith("_length_m")
]

length_results = []

for column in muscle_columns:

    values = df[column].to_numpy()

    finite = np.all(np.isfinite(values))
    positive = np.all(values > 0)

    valid = finite and positive

    length_results.append(valid)

    print(
        f"{column}: {'PASS' if valid else 'FAIL'}"
        f" | Minimum: {np.nanmin(values):.6f} m"
        f" | Maximum: {np.nanmax(values):.6f} m"
    )

# ==================================================
# 7. CALCULATE LENGTH CHANGES
# ==================================================

print("\n[6] MUSCLE LENGTH CHANGE (0 TO 120 DEGREES)")

percentage_changes = {}

for column in muscle_columns:

    initial = df[column].iloc[0]
    final = df[column].iloc[-1]

    percentage_change = (
        (final - initial) / initial
    ) * 100

    percentage_changes[column] = percentage_change

    print(
        f"{column}: {percentage_change:+.2f}%"
    )

# ==================================================
# 8. CHECK OVERALL VALIDATION STATUS
# ==================================================

print("\n[7] OVERALL VALIDATION")

data_complete = df[required_columns].notnull().all().all()

all_lengths_valid = all(length_results)

overall_pass = (
    data_complete
    and all_lengths_valid
    and angles_valid
)

status = "PASS" if overall_pass else "FAIL"

print("Data completeness:", "PASS" if data_complete else "FAIL")
print("Muscle lengths:", "PASS" if all_lengths_valid else "FAIL")
print("Elbow angles:", "PASS" if angles_valid else "FAIL")

print("\nOVERALL STATUS:", status)

# ==================================================
# 9. GENERATE VALIDATION REPORT
# ==================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(REPORT_FILE, "w", encoding="utf-8") as file:

    file.write("OPENSIM MUSCLE LENGTH VALIDATION REPORT\n")
    file.write("=" * 55 + "\n\n")

    file.write(f"Overall status: {status}\n\n")

    file.write("DATASET INFORMATION\n")
    file.write(f"Rows: {len(df)}\n")
    file.write(f"Columns: {len(df.columns)}\n\n")

    file.write("MUSCLE LENGTH RESULTS\n")

    for column in muscle_columns:
        file.write(
            f"{column}: {df[column].tolist()}\n"
        )

    file.write("\nPERCENTAGE CHANGES\n")

    for column, change in percentage_changes.items():
        file.write(
            f"{column}: {change:+.2f}%\n"
        )

    file.write("\nVALIDATION STATUS\n")
    file.write(f"Data completeness: {data_complete}\n")
    file.write(f"Muscle lengths valid: {all_lengths_valid}\n")
    file.write(f"Elbow angles valid: {angles_valid}\n")

    file.write(
        "\nNote: These are model-derived muscle-tendon "
        "path lengths, not measured biological muscle lengths.\n"
    )

print("\nValidation report saved:")
print(REPORT_FILE)

print("\n" + "=" * 55)
print("VALIDATION PROCESS COMPLETED")
print("=" * 55)

