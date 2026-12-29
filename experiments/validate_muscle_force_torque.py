import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

INPUT_FILE = Path(__file__).resolve().parents[1] / "results" / "muscle_force_torque_equilibrated.csv"

OUTPUT_FILE = Path(__file__).resolve().parents[1] / "results" / "force_torque_validation.txt"

MUSCLES = [
    "BIClong",
    "BICshort",
    "TRIlong",
    "TRIlat",
    "BRA"
]

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(INPUT_FILE)

print("\nMUSCLE FORCE AND TORQUE VALIDATION")
print("=" * 55)

# ==========================================
# 3. FORCE VALIDATION
# ==========================================

print("\n[1] FORCE VALIDATION")

force_pass = True

for muscle in MUSCLES:

    values = df[f"{muscle}_force_N"].to_numpy()

    valid = (
        np.all(np.isfinite(values))
        and np.all(values >= 0)
    )

    force_pass &= valid

    print(f"{muscle}: {'PASS' if valid else 'FAIL'}")

# ==========================================
# 4. MOMENT ARM VALIDATION
# ==========================================

print("\n[2] MOMENT ARM VALIDATION")

moment_arm_pass = True

for muscle in MUSCLES:

    values = df[f"{muscle}_moment_arm_m"].to_numpy()

    valid = np.all(np.isfinite(values))

    moment_arm_pass &= valid

    print(f"{muscle}: {'PASS' if valid else 'FAIL'}")

# ==========================================
# 5. TORQUE CALCULATION VALIDATION
# ==========================================

print("\n[3] INDIVIDUAL TORQUE VALIDATION")

torque_pass = True

for muscle in MUSCLES:

    calculated = (
        df[f"{muscle}_force_N"]
        * df[f"{muscle}_moment_arm_m"]
    )

    recorded = df[f"{muscle}_torque_Nm"]

    valid = np.allclose(
        calculated,
        recorded,
        rtol=1e-6,
        atol=1e-8
    )

    torque_pass &= valid

    print(f"{muscle}: {'PASS' if valid else 'FAIL'}")

# ==========================================
# 6. TOTAL TORQUE VALIDATION
# ==========================================

print("\n[4] TOTAL TORQUE VALIDATION")

torque_columns = [
    f"{muscle}_torque_Nm"
    for muscle in MUSCLES
]

calculated_total = df[torque_columns].sum(axis=1)

total_valid = np.allclose(
    calculated_total,
    df["total_muscle_torque_Nm"],
    rtol=1e-6,
    atol=1e-8
)

print("Total torque:", "PASS" if total_valid else "FAIL")

# ==========================================
# 7. FINAL REPORT
# ==========================================

overall = (
    force_pass
    and moment_arm_pass
    and torque_pass
    and total_valid
)

print("\n[5] FINAL STATUS")
print("=" * 55)

print("Force validation:", force_pass)
print("Moment arm validation:", moment_arm_pass)
print("Individual torque validation:", torque_pass)
print("Total torque validation:", total_valid)

print("\nOVERALL:", "PASS" if overall else "FAIL")

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

    file.write("MUSCLE FORCE AND TORQUE VALIDATION\n")
    file.write("=" * 55 + "\n")
    file.write(f"Overall status: {overall}\n\n")
    file.write(df.to_string(index=False))

print("\nReport saved:", OUTPUT_FILE)

