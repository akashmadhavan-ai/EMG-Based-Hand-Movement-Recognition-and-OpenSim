import opensim as osim
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math

from pathlib import Path

# ==================================================
# 1. CONFIGURATION
# ==================================================

MODEL_PATH = Path(
    r"C:\Users\Akash\Documents\OpenSim\4.6-2026-04-11-a0637fa\Models\Arm26\arm26.osim"
)

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ELBOW_ANGLES = [0, 30, 60, 90, 120]

MUSCLE_NAMES = [
    "BIClong",
    "BICshort",
    "TRIlong",
    "TRIlat",
    "BRA"
]

ACTIVATION_LEVEL = 0.5

# ==================================================
# 2. LOAD MODEL
# ==================================================

print("\nLoading OpenSim model...")

model = osim.Model(str(MODEL_PATH))
state = model.initSystem()

coordinates = model.getCoordinateSet()
elbow = coordinates.get("r_elbow_flex")

muscles = model.getMuscles()

print("Model loaded successfully.")

# ==================================================
# 3. MUSCLE FORCE ANALYSIS
# ==================================================

results = []

for angle in ELBOW_ANGLES:

    print(f"\nProcessing elbow angle: {angle} degrees")

    angle_rad = math.radians(angle)

    # Set joint position
    elbow.setValue(state, angle_rad)

    model.realizePosition(state)

    # Set activation for selected muscles
    for muscle_name in MUSCLE_NAMES:

        muscle = muscles.get(muscle_name)

        muscle.setActivation(
            state,
            ACTIVATION_LEVEL
        )

    # Establish muscle-tendon equilibrium
    print("Equilibrating muscles...")

    model.equilibrateMuscles(state)

    model.realizePosition(state)
    model.realizeVelocity(state)
    model.realizeDynamics(state)

    row = {
        "elbow_angle_deg": angle,
        "activation": ACTIVATION_LEVEL
    }

    total_torque = 0.0

    for muscle_name in MUSCLE_NAMES:

        muscle = muscles.get(muscle_name)

        # Extract tendon force
        force = muscle.getTendonForce(state)

        # Extract moment arm
        moment_arm = muscle.computeMomentArm(
            state,
            elbow
        )

        # Signed torque contribution
        torque = force * moment_arm

        row[f"{muscle_name}_force_N"] = force

        row[f"{muscle_name}_moment_arm_m"] = moment_arm

        row[f"{muscle_name}_torque_Nm"] = torque

        total_torque += torque

    row["total_muscle_torque_Nm"] = total_torque

    results.append(row)

# ==================================================
# 4. SAVE RESULTS
# ==================================================

df = pd.DataFrame(results)

csv_path = OUTPUT_DIR / "muscle_force_torque_equilibrated.csv"

df.to_csv(csv_path, index=False)

print("\nEQUILIBRATED FORCE AND TORQUE RESULTS")

print(df.to_string(index=False))

print("\nCSV saved:", csv_path)

# ==================================================
# 5. BASIC NUMERICAL VALIDATION
# ==================================================

force_columns = [
    col for col in df.columns
    if col.endswith("_force_N")
]

print("\nFORCE VALIDATION")

for column in force_columns:

    values = df[column].to_numpy()

    valid = (
        np.all(np.isfinite(values))
        and np.all(values >= 0)
    )

    print(
        f"{column}: {'PASS' if valid else 'FAIL'}"
    )

# ==================================================
# 6. FORCE GRAPH
# ==================================================

plt.figure(figsize=(10, 6))

for muscle_name in MUSCLE_NAMES:

    plt.plot(
        df["elbow_angle_deg"],
        df[f"{muscle_name}_force_N"],
        marker="o",
        label=muscle_name
    )

plt.xlabel("Elbow Flexion Angle (degrees)")
plt.ylabel("Tendon Force (N)")

plt.title("Equilibrated Muscle Force vs Elbow Flexion")

plt.legend()
plt.grid(True)
plt.tight_layout()

force_plot = OUTPUT_DIR / "muscle_force_equilibrated.png"

plt.savefig(force_plot, dpi=300)
plt.show()

# ==================================================
# 7. TORQUE GRAPH
# ==================================================

plt.figure(figsize=(10, 6))

for muscle_name in MUSCLE_NAMES:

    plt.plot(
        df["elbow_angle_deg"],
        df[f"{muscle_name}_torque_Nm"],
        marker="o",
        label=muscle_name
    )

plt.plot(
    df["elbow_angle_deg"],
    df["total_muscle_torque_Nm"],
    marker="s",
    linewidth=2,
    label="Total muscle torque"
)

plt.xlabel("Elbow Flexion Angle (degrees)")
plt.ylabel("Torque (Nm)")

plt.title("Equilibrated Muscle Torque vs Elbow Flexion")

plt.legend()
plt.grid(True)
plt.tight_layout()

torque_plot = OUTPUT_DIR / "muscle_torque_equilibrated.png"

plt.savefig(torque_plot, dpi=300)
plt.show()

print("\nAnalysis completed.")

