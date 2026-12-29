import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

INPUT_FILE = Path(__file__).resolve().parents[1] / "results" / "muscle_activation_results.csv"

OUTPUT_FILE = Path(__file__).resolve().parents[1] / "results" / "activation_validation.txt"

MUSCLES = [
    "BIClong",
    "BICshort",
    "TRIlong",
    "TRIlat",
    "BRA"
]

EXPECTED_ACTIVATIONS = [10, 25, 50, 75, 100]

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(INPUT_FILE)

print("\nMUSCLE ACTIVATION VALIDATION")
print("=" * 50)

# ==========================================
# 3. CHECK DATA
# ==========================================

print("\n[1] DATA COMPLETENESS")

missing = df.isnull().sum().sum()

print("Rows:", len(df))
print("Missing values:", missing)

data_pass = len(df) == 5 and missing == 0

# ==========================================
# 4. CHECK ACTIVATION LEVELS
# ==========================================

print("\n[2] ACTIVATION LEVELS")

actual = df["activation_percent"].tolist()

activation_pass = actual == EXPECTED_ACTIVATIONS

print("Expected:", EXPECTED_ACTIVATIONS)
print("Actual:", actual)
print("Status:", "PASS" if activation_pass else "FAIL")

# ==========================================
# 5. CHECK MUSCLE FORCES
# ==========================================

print("\n[3] MUSCLE FORCE CHECKS")

force_pass = True

for muscle in MUSCLES:

    values = df[f"{muscle}_force_N"].to_numpy()

    valid = (
        np.all(np.isfinite(values))
        and np.all(values >= 0)
        and np.all(np.diff(values) >= -1e-8)
    )

    force_pass &= valid

    print(f"{muscle}: {'PASS' if valid else 'FAIL'}")

# ==========================================
# 6. CHECK TORQUE CALCULATIONS
# ==========================================

print("\n[4] TORQUE CALCULATIONS")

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
# 7. CHECK NET TORQUE
# ==========================================

print("\n[5] NET TORQUE")

calculated_net = (
    df["flexor_torque_Nm"]
    + df["extensor_torque_Nm"]
)

net_pass = np.allclose(
    calculated_net,
    df["net_muscle_torque_Nm"],
    rtol=1e-6,
    atol=1e-8
)

print("Net torque:", "PASS" if net_pass else "FAIL")

# ==========================================
# 8. OVERALL STATUS
# ==========================================

overall = (
    data_pass
    and activation_pass
    and force_pass
    and torque_pass
    and net_pass
)

print("\n[6] FINAL VALIDATION")
print("=" * 50)

print("Data:", data_pass)
print("Activation:", activation_pass)
print("Forces:", force_pass)
print("Individual torque:", torque_pass)
print("Net torque:", net_pass)

print("\nOVERALL:", "PASS" if overall else "FAIL")

# ==========================================
# 9. SAVE REPORT
# ==========================================

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

    file.write("MUSCLE ACTIVATION VALIDATION\n")
    file.write("=" * 50 + "\n")

    file.write(f"Overall status: {overall}\n\n")

    file.write(df.to_string(index=False))

print("\nReport saved:", OUTPUT_FILE)

