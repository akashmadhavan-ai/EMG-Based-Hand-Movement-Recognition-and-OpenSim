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

# Numerical derivative step
STEP_DEG = 0.1
STEP_RAD = math.radians(STEP_DEG)


# ==================================================
# 2. LOAD OPENSIM MODEL
# ==================================================

print("\nLoading OpenSim model...")

model = osim.Model(str(MODEL_PATH))
state = model.initSystem()

coordinates = model.getCoordinateSet()
elbow = coordinates.get("r_elbow_flex")

muscles = model.getMuscles()

print("Model loaded successfully.")


# ==================================================
# 3. FUNCTION TO CALCULATE MUSCLE LENGTH
# ==================================================

def calculate_length(muscle, angle_rad):

    elbow.setValue(state, angle_rad)

    model.realizePosition(state)

    return muscle.getLength(state)


# ==================================================
# 4. CALCULATE MOMENT ARMS
# ==================================================

results = []

print("\nStarting moment arm calculations...")

for angle in ELBOW_ANGLES:

    angle_rad = math.radians(angle)

    row = {
        "elbow_angle_deg": angle
    }

    for muscle_name in MUSCLE_NAMES:

        muscle = muscles.get(muscle_name)

        # ------------------------------------------
        # A. OpenSim built-in moment arm
        # ------------------------------------------

        elbow.setValue(state, angle_rad)

        model.realizePosition(state)

        opensim_moment_arm = muscle.computeMomentArm(
            state, elbow
        )

        # ------------------------------------------
        # B. Numerical derivative
        # ------------------------------------------

        if angle == 0:

            # Forward difference at lower boundary
            length_1 = calculate_length(
                muscle, angle_rad
            )

            length_2 = calculate_length(
                muscle, angle_rad + STEP_RAD
            )

            derivative = (
                length_2 - length_1
            ) / STEP_RAD

        else:

            # Central difference
            length_plus = calculate_length(
                muscle, angle_rad + STEP_RAD
            )

            length_minus = calculate_length(
                muscle, angle_rad - STEP_RAD
            )

            derivative = (
                length_plus - length_minus
            ) / (2 * STEP_RAD)

        numerical_moment_arm = -derivative

        # ------------------------------------------
        # C. Store results
        # ------------------------------------------

        row[f"{muscle_name}_opensim_m"] = (
            opensim_moment_arm
        )

        row[f"{muscle_name}_numerical_m"] = (
            numerical_moment_arm
        )

    results.append(row)

    print(f"Processed elbow angle: {angle} degrees")


# ==================================================
# 5. SAVE RESULTS
# ==================================================

df = pd.DataFrame(results)

csv_path = OUTPUT_DIR / "muscle_moment_arms.csv"

df.to_csv(csv_path, index=False)

print("\nMoment arm results:")
print(df.to_string(index=False))

print("\nCSV saved:", csv_path)


# ==================================================
# 6. GENERATE MOMENT ARM GRAPH
# ==================================================

plt.figure(figsize=(11, 7))

for muscle_name in MUSCLE_NAMES:

    column = f"{muscle_name}_opensim_m"

    plt.plot(
        df["elbow_angle_deg"],
        df[column],
        marker="o",
        label=muscle_name
    )

plt.xlabel("Elbow Flexion Angle (degrees)")
plt.ylabel("Muscle Moment Arm (metres)")

plt.title(
    "Muscle Moment Arm vs Elbow Flexion"
)

plt.grid(True)
plt.legend()
plt.tight_layout()

plot_path = OUTPUT_DIR / "muscle_moment_arm_plot.png"

plt.savefig(plot_path, dpi=300)

plt.show()

print("\nGraph saved:", plot_path)

print("\nMoment arm analysis completed.")