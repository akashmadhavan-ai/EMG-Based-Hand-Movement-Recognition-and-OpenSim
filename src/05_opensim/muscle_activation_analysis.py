import opensim as osim
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
import math

# ==================================================
# 1. CONFIGURATION
# ==================================================

MODEL_PATH = Path(
    r"C:\Users\Akash\Documents\OpenSim\4.6-2026-04-11-a0637fa\Models\Arm26\arm26.osim"
)

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ELBOW_ANGLE = 90

ACTIVATION_LEVELS = [
    0.10,
    0.25,
    0.50,
    0.75,
    1.00
]

MUSCLE_NAMES = [
    "BIClong",
    "BICshort",
    "TRIlong",
    "TRIlat",
    "BRA"
]

# ==================================================
# 2. LOAD MODEL
# ==================================================

print("\nLoading OpenSim model...")

model = osim.Model(str(MODEL_PATH))

model.initSystem()

coordinates = model.getCoordinateSet()

muscles = model.getMuscles()

print("Model loaded successfully.")

# ==================================================
# 3. ACTIVATION EXPERIMENT
# ==================================================

results = []

print("\nStarting activation analysis...")

for activation in ACTIVATION_LEVELS:

    print(f"\nTesting activation: {activation * 100:.0f}%")

    # Create a fresh state for every trial
    state = model.initSystem()

    elbow = model.getCoordinateSet().get("r_elbow_flex")

    # Set elbow position
    elbow.setValue(
        state,
        math.radians(ELBOW_ANGLE)
    )

    model.realizePosition(state)

    # Set activation for selected muscles
    for muscle_name in MUSCLE_NAMES:

        muscle = model.getMuscles().get(muscle_name)

        muscle.setActivation(state, activation)

    # Establish muscle-tendon equilibrium
    model.equilibrateMuscles(state)

    model.realizePosition(state)
    model.realizeVelocity(state)
    model.realizeDynamics(state)

    row = {
        "activation_percent": activation * 100,
        "elbow_angle_deg": ELBOW_ANGLE
    }

    total_torque = 0.0

    flexor_torque = 0.0
    extensor_torque = 0.0

    for muscle_name in MUSCLE_NAMES:

        muscle = model.getMuscles().get(muscle_name)

        force = muscle.getTendonForce(state)

        moment_arm = muscle.computeMomentArm(
            state,
            elbow
        )

        torque = force * moment_arm

        row[f"{muscle_name}_force_N"] = force

        row[f"{muscle_name}_moment_arm_m"] = moment_arm

        row[f"{muscle_name}_torque_Nm"] = torque

        total_torque += torque

        # Classify contribution by moment-arm sign
        if moment_arm > 0:
            flexor_torque += torque

        elif moment_arm < 0:
            extensor_torque += torque

    row["flexor_torque_Nm"] = flexor_torque

    row["extensor_torque_Nm"] = extensor_torque

    row["net_muscle_torque_Nm"] = total_torque

    results.append(row)

# ==================================================
# 4. SAVE RESULTS
# ==================================================

df = pd.DataFrame(results)

csv_path = OUTPUT_DIR / "muscle_activation_results.csv"

df.to_csv(csv_path, index=False)

print("\nACTIVATION ANALYSIS RESULTS")

print(df.to_string(index=False))

print("\nCSV saved:", csv_path)

# ==================================================
# 5. FORCE GRAPH
# ==================================================

plt.figure(figsize=(10, 6))

for muscle_name in MUSCLE_NAMES:

    plt.plot(
        df["activation_percent"],
        df[f"{muscle_name}_force_N"],
        marker="o",
        label=muscle_name
    )

plt.xlabel("Muscle Activation (%)")
plt.ylabel("Muscle Force (N)")

plt.title("Muscle Force vs Activation at 90° Elbow Flexion")

plt.grid(True)