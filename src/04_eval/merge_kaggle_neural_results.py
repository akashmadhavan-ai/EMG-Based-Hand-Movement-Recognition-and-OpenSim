from pathlib import Path
import pandas as pd

root = Path("results/loso40_neural")
raw_parts = sorted((root / "raw_parts").glob("**/loso_neural_raw.csv"))
if not raw_parts:
    raise FileNotFoundError("No loso_neural_raw.csv files found under results/loso40_neural/raw_parts/")

df = pd.concat([pd.read_csv(p) for p in raw_parts], ignore_index=True)
# Keep latest entry if a subject was re-run (e.g., S4-S5 full FT vs earlier run)
df = df.drop_duplicates(subset=["subject", "k_reps"], keep="last")
df = df.sort_values(["subject", "k_reps"]).reset_index(drop=True)

df.to_csv(root / "loso40_neural_raw.csv", index=False)
summary = (
    df.groupby("k_reps")[["window_macro_f1", "trial_macro_f1"]]
    .agg(["mean", "std"])
    .round(4)
)
summary.to_csv(root / "loso40_neural_summary.csv")

print(f"Merged {df['subject'].nunique()} subjects from {len(raw_parts)} CSV part(s).")
print("\n=== EMGTransformer (patch_size=40) ===")
print(summary.to_string())

base_path = Path("results/loso40_calibration/loso40_baseline_summary.csv")
if base_path.exists():
    print("\n=== Hudgins + LogReg Baseline ===")
    print(pd.read_csv(base_path).to_string(index=False))
