import numpy as np
import pandas as pd
from scipy.io import loadmat

file_path = r"D:\OpenSim_Project\datasets\raw\S1_E1_A1.mat"

data = loadmat(file_path)

stimulus = data["stimulus"].flatten()
repetition = data["repetition"].flatten()

df = pd.DataFrame({
    "stimulus": stimulus,
    "repetition": repetition
})

print("STIMULUS AND REPETITION COMBINATIONS")
print("=" * 55)

summary = (
    df.groupby(["stimulus", "repetition"])
    .size()
    .reset_index(name="samples")
)

print(summary.to_string(index=False))

print("\nUNIQUE REPETITION LABELS")
print(np.unique(repetition))

print("\nUNIQUE REPEATED LABELS")
print(np.unique(data["rerepetition"]))