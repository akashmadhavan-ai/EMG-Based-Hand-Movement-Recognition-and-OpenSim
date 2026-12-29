from pathlib import Path
from scipy.io import whosmat

file_path = Path(__file__).resolve().parents[1] / "datasets" / "raw" / "S1_E1_A1.mat"

print("=" * 55)
print("NINAPRO DB2 - MATLAB FILE INSPECTION")
print("=" * 55)

variables = whosmat(file_path)

for name, shape, data_type in variables:
    print(f"\nVariable: {name}")
    print(f"Shape: {shape}")
    print(f"Data type: {data_type}")

print("\nInspection completed.")