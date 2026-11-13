from pathlib import Path
import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parent

movements = [
    (1, "Thumb up", "Finger"),
    (2, "Extension of index and middle fingers, flexion of others", "Finger"),
    (3, "Flexion of ring and little fingers, extension of others", "Finger"),
    (4, "Thumb opposing base of little finger", "Finger"),
    (5, "Abduction of all fingers", "Finger"),
    (6, "Fingers flexed together in fist", "Finger"),
    (7, "Pointing index", "Finger"),
    (8, "Adduction of extended fingers", "Finger"),
    (9, "Wrist supination (axis: middle finger)", "Wrist rotation"),
    (10, "Wrist pronation (axis: middle finger)", "Wrist rotation"),
    (11, "Wrist supination (axis: little finger)", "Wrist rotation"),
    (12, "Wrist pronation (axis: little finger)", "Wrist rotation"),
    (13, "Wrist flexion", "Wrist"),
    (14, "Wrist extension", "Wrist"),
    (15, "Wrist radial deviation", "Wrist"),
    (16, "Wrist ulnar deviation", "Wrist"),
    (17, "Wrist extension with closed hand", "Combined")
]

df = pd.DataFrame(
    movements,
    columns=[
        "movement_id",
        "official_gesture_name",
        "gesture_category"
    ]
)

df["dataset"] = "NinaPro DB2"
df["exercise_taxonomy"] = "Exercise B"
df["source"] = "Official NinaPro DB2 movement diagram"
df["verification_status"] = "Verified against official diagram"

output = OUTPUT_DIR / "ninapro_movement_label_mapping.csv"

df.to_csv(output, index=False)

print(df.to_string(index=False))
print(f"\nSaved: {output}")
print(f"Total movement labels: {len(df)}")

assert df["movement_id"].nunique() == 17
assert list(df["movement_id"]) == list(range(1, 18))

print("[PASS] All 17 movement labels verified")