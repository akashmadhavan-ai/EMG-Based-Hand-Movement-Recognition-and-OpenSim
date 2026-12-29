from pathlib import Path
import numpy as np
import pandas as pd

trial_path = (
    Path(__file__).resolve().parents[1] / "results"
    r"\emg_12channel_trial_features.csv"
)

summary_path = (
    Path(__file__).resolve().parents[1] / "results"
    r"\emg_12channel_summary.csv"
)

df = pd.read_csv(trial_path)
summary = pd.read_csv(summary_path)

print("MULTI-CHANNEL EMG VALIDATION")
print("=" * 55)

# 1. Data completeness
print("\n[1] DATA COMPLETENESS")

print("Trial records:", len(df))
print("Expected records:", 1224)
print("Missing values:", df.isna().sum().sum())

# 2. Movement and channel coverage
print("\n[2] MOVEMENT AND CHANNEL COVERAGE")

print("Movements:", df["movement"].nunique())
print("Repetitions:", df["repetition"].nunique())
print("Channels:", df["channel"].nunique())

# 3. Expected combinations
expected = pd.MultiIndex.from_product(
    [range(1, 18), range(1, 7), range(1, 13)],
    names=["movement", "repetition", "channel"]
)

actual = pd.MultiIndex.from_frame(
    df[["movement", "repetition", "channel"]]
)

print("Missing combinations:", len(expected.difference(actual)))
print("Duplicate combinations:", actual.duplicated().sum())

# 4. Numerical checks
print("\n[3] NUMERICAL VALIDATION")

print("Finite RMS:", np.isfinite(df["RMS"]).all())
print("Finite MAV:", np.isfinite(df["MAV"]).all())

print("Nonnegative RMS:", (df["RMS"] >= 0).all())
print("Nonnegative MAV:", (df["MAV"] >= 0).all())

# 5. Summary validation
print("\n[4] SUMMARY VALIDATION")

print("Summary records:", len(summary))
print("Expected summary records:", 204)

print(
    "All groups have 6 repetitions:",
    (summary["repetitions"] == 6).all()
)

print("Finite mean RMS:", np.isfinite(summary["mean_RMS"]).all())
print("Finite mean MAV:", np.isfinite(summary["mean_MAV"]).all())

# Final result
checks = [
    len(df) == 1224,
    df.isna().sum().sum() == 0,
    len(expected.difference(actual)) == 0,
    actual.duplicated().sum() == 0,
    np.isfinite(df["RMS"]).all(),
    np.isfinite(df["MAV"]).all(),
    (df["RMS"] >= 0).all(),
    (df["MAV"] >= 0).all(),
    len(summary) == 204,
    (summary["repetitions"] == 6).all()
]

print("\n[5] FINAL RESULT")
print("=" * 55)

print("Checks passed:", sum(checks), "/", len(checks))
print("OVERALL:", "PASS" if all(checks) else "FAIL")