import pandas as pd
from pathlib import Path

base_path = Path("results/loso40_calibration/loso40_baseline_summary.csv")
nn_path = Path("results/results_part3/loso_neural_summary.csv")
conf_path = Path("results/loso40_confidence_summary.csv")

print("=== 1. Hudgins + LogReg Baseline (40 subjects) ===")
print(pd.read_csv(base_path).to_string(index=False))

print("\n=== 2. Neural Model Part 3 (S21-S40) ===")
print(pd.read_csv(nn_path).to_string(index=False))

print("\n=== 3. Confidence Extremes (All 40 subjects) ===")
cdf = pd.read_csv(conf_path).sort_values("soft_T1_00", ascending=False)
print("Top 5 highest confidence (T=1.00 -> T=0.35):")
print(cdf.head(5).to_string(index=False))
print("\nBottom 5 lowest confidence (T=1.00 -> T=0.35):")
print(cdf.tail(5).to_string(index=False))
