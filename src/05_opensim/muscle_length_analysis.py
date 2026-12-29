import opensim as osim
import pandas as pd
import matplotlib.pyplot as plt
import math
from pathlib import Path

# 1. Model location
MODEL_PATH = Path(
    r"C:\Users\Akash\Documents\OpenSim\4.6-2026-04-11-a0637fa\Models\Arm26\arm26.osim"
)

# 2. Output location on D drive
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 3. Experimental elbow angles
ELBOW_ANGLES = [0, 30, 60, 90, 120]

# 4. Selected muscles
MUSCLE_NAMES = [
    "BIClong",
    "BICshort",
    "TRIlong",
    "TRIlat",
    "BRA"
]

# 5. Load OpenSim model
print("Loading OpenSim model...")

model = osim.Model(str(MODEL_PATH))
state = model.initSystem()

print("Model loaded successfully.")

# 6. Get elbow coordinate
elbow = model.getCoordinateSet().get("r_elbow_flex")
muscles = model.getMuscles()

results = []

# 7. Calculate muscle lengths
for angle in ELBOW_ANGLES:

    elbow.setValue(state, math.radians(angle))
    model.realizePosition(state)

    row = {"elbow_angle_deg": angle}

    for muscle_name in MUSCLE_NAMES:

        muscle = muscles.get(muscle_name)
        length = muscle.getLength(state)

        row[f"{muscle_name}_length_m"] = length

    results.append(row)

    print(f"Processed elbow angle: {angle} degrees")

# 8. Save numerical results
df = pd.DataFrame(results)

csv_path = OUTPUT_DIR / "muscle_lengths.csv"
df.to_csv(csv_path, index=False)

print("\nMuscle length results:")
print(df.to_string(index=False))

# 9. Generate graph
plt.figure(figsize=(10, 6))

for muscle_name in MUSCLE_NAMES:

    column = f"{muscle_name}_length_m"

    plt.plot(
        df["elbow_angle_deg"],
        df[column],
        marker="o",
        label=muscle_name
    )

plt.xlabel("Elbow Flexion Angle (degrees)")
plt.ylabel("Muscle-Tendon Length (metres)")
plt.title("Muscle-Tendon Length vs Elbow Flexion")
plt.legend()
plt.grid(True)
plt.tight_layout()

plot_path = OUTPUT_DIR / "muscle_length_plot.png"

plt.savefig(plot_path, dpi=300)
plt.show()

print("\nGraph saved:", plot_path)

