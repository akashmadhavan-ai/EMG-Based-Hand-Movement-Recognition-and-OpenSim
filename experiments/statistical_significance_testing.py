from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import friedmanchisquare
from statsmodels.stats.multitest import multipletests


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_DIR / "results"
CSV_DIR = RESULTS_DIR / "CSV"

CSV_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = (
    CSV_DIR / "normalized_emg_subject_movement_summary.csv"
)


# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

SUBJECTS = [
    "S1", "S2", "S3", "S4", "S5"
]

MOVEMENTS = list(range(1, 18))

CHANNELS = list(range(1, 13))

FEATURES = [
    "RMS",
    "MAV"
]

EXPECTED_SUBJECTS = 5
EXPECTED_MOVEMENTS = 17
EXPECTED_CHANNELS = 12

EXPECTED_ROWS = (
    EXPECTED_SUBJECTS
    * EXPECTED_MOVEMENTS
    * EXPECTED_CHANNELS
)

ALPHA = 0.05


# ============================================================
# 3. LOAD DATA
# ============================================================

if not INPUT_FILE.exists():

    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

print("Starting statistical significance testing...")

print(f"Input file: {INPUT_FILE}")

print(f"Total records: {len(df)}")


# ============================================================
# 4. VALIDATE INPUT STRUCTURE
# ============================================================

required_columns = [
    "subject",
    "movement",
    "channel",
    "RMS",
    "MAV"
]

missing_columns = (
    set(required_columns) - set(df.columns)
)

if missing_columns:

    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


if len(df) != EXPECTED_ROWS:

    raise ValueError(
        f"Expected {EXPECTED_ROWS} rows, "
        f"found {len(df)}"
    )


if set(df["subject"].unique()) != set(SUBJECTS):

    raise ValueError(
        "Unexpected subject IDs."
    )


if set(df["movement"].unique()) != set(MOVEMENTS):

    raise ValueError(
        "Unexpected movement labels."
    )


if set(df["channel"].unique()) != set(CHANNELS):

    raise ValueError(
        "Unexpected channel labels."
    )


if df.duplicated(
    ["subject", "movement", "channel"]
).any():

    raise ValueError(
        "Duplicate subject-movement-channel records."
    )


if df[FEATURES].isna().any().any():

    raise ValueError(
        "Missing RMS or MAV values detected."
    )


if not np.isfinite(
    df[FEATURES].to_numpy()
).all():

    raise ValueError(
        "Infinite or invalid feature values detected."
    )


if (df[FEATURES] < 0).any().any():

    raise ValueError(
        "Negative RMS or MAV values detected."
    )


print(
    "\n[PASS] Experimental structure validated"
)


# ============================================================
# 5. FRIEDMAN TEST
# ============================================================

results = []

print(
    "\n========== FRIEDMAN TEST =========="
)

for feature in FEATURES:

    print(
        f"\nTesting feature: {feature}"
    )

    for channel in CHANNELS:

        channel_data = df[
            df["channel"] == channel
        ]

        # Rows = subjects
        # Columns = movements

        matrix = channel_data.pivot(

            index="subject",

            columns="movement",

            values=feature

        ).reindex(

            index=SUBJECTS,

            columns=MOVEMENTS

        )

        # Ensure all observations exist

        if matrix.isna().any().any():

            raise ValueError(
                f"Missing observations: "
                f"{feature}, CH{channel}"
            )

        # Check repeated observations

        if (
            matrix.nunique(axis=1) < 2
        ).any():

            raise ValueError(
                f"Constant subject profile: "
                f"{feature}, CH{channel}"
            )

        # Friedman test

        statistic, p_value = friedmanchisquare(

            *[
                matrix[movement].to_numpy()

                for movement in MOVEMENTS
            ]

        )

        # Kendall's W effect size

        n = EXPECTED_SUBJECTS

        k = EXPECTED_MOVEMENTS

        kendall_w = (
            statistic / (n * (k - 1))
        )

        results.append({

            "feature": feature,

            "channel": channel,

            "subjects": n,

            "movements": k,

            "friedman_statistic": float(
                statistic
            ),

            "p_value": float(
                p_value
            ),

            "kendall_W": float(
                kendall_w
            )

        })

        print(

            f"CH{channel:02d} | "

            f"Statistic={statistic:.4f} | "

            f"p={p_value:.8f} | "

            f"Kendall W={kendall_w:.4f}"

        )


results_df = pd.DataFrame(results)


# ============================================================
# 6. BENJAMINI-HOCHBERG CORRECTION
# ============================================================

# Correct 12 channel tests separately
# for RMS and MAV.

results_df["p_adjusted_BH"] = np.nan

for feature in FEATURES:

    mask = (
        results_df["feature"] == feature
    )

    adjusted_p_values = multipletests(

        results_df.loc[
            mask,
            "p_value"
        ],

        alpha=ALPHA,

        method="fdr_bh"

    )[1]

    results_df.loc[
        mask,
        "p_adjusted_BH"
    ] = adjusted_p_values


results_df["significant"] = (

    results_df["p_adjusted_BH"] < ALPHA

)


# ============================================================
# 7. INTERPRETATION LABELS
# ============================================================

def interpret_kendall_w(value):

    if value < 0.10:
        return "Very small"

    elif value < 0.30:
        return "Small"

    elif value < 0.50:
        return "Moderate"

    else:
        return "Large"


results_df["kendall_W_interpretation"] = (

    results_df["kendall_W"]

    .apply(interpret_kendall_w)

)


# ============================================================
# 8. SAVE FRIEDMAN RESULTS
# ============================================================

output_file = (

    CSV_DIR

    / "movement_friedman_test_results.csv"

)

results_df.to_csv(

    output_file,

    index=False

)

print(
    f"\nFriedman results saved: {output_file}"
)


# ============================================================
# 9. SUBJECT DESCRIPTIVE SUMMARY
# ============================================================

subject_summary = (

    df.groupby("subject")[["RMS", "MAV"]]

    .agg(["mean", "std"])

    .reset_index()

)


# Flatten multi-level column names

subject_summary.columns = [

    "_".join(
        str(value)
        for value in column
        if value
    )

    for column in subject_summary.columns

]


subject_output = (

    CSV_DIR

    / "statistical_subject_descriptive_summary.csv"

)

subject_summary.to_csv(

    subject_output,

    index=False

)


# ============================================================
# 10. STATISTICAL SUMMARY
# ============================================================

statistical_summary = (

    results_df.groupby("feature")

    .agg(

        channels_tested=(
            "channel",
            "count"
        ),

        significant_channels=(
            "significant",
            "sum"
        ),

        mean_kendall_W=(
            "kendall_W",
            "mean"
        ),

        minimum_adjusted_p=(
            "p_adjusted_BH",
            "min"
        ),

        maximum_adjusted_p=(
            "p_adjusted_BH",
            "max"
        )

    )

    .reset_index()

)


summary_output = (

    CSV_DIR

    / "movement_friedman_summary.csv"

)

statistical_summary.to_csv(

    summary_output,

    index=False

)


# ============================================================
# 11. VALIDATION
# ============================================================

checks = {

    "Five subjects present":

        df["subject"].nunique()
        == EXPECTED_SUBJECTS,


    "Seventeen movements present":

        df["movement"].nunique()
        == EXPECTED_MOVEMENTS,


    "Twelve channels present":

        df["channel"].nunique()
        == EXPECTED_CHANNELS,


    "Expected 204 movement-channel groups":

        len(
            df.groupby(["movement", "channel"])
        ) == (
            EXPECTED_MOVEMENTS
            * EXPECTED_CHANNELS
        ),


    "Only RMS and MAV analysed":

        set(results_df["feature"].unique())
        == set(FEATURES),


    "Twelve channel tests per feature":

        (
            results_df.groupby("feature").size()
            == EXPECTED_CHANNELS
        ).all(),


    "All p-values within valid range":

        results_df["p_value"].between(
            0, 1
        ).all(),


    "All adjusted p-values within valid range":

        results_df["p_adjusted_BH"].between(
            0, 1
        ).all(),


    "All Kendall W values valid":

        results_df["kendall_W"].between(
            0, 1
        ).all(),


    "No missing statistical results":

        results_df[
            [
                "p_value",
                "p_adjusted_BH",
                "kendall_W"
            ]
        ].notna().all().all()

}


# ============================================================
# 12. PRINT VALIDATION RESULTS
# ============================================================

print(
    "\n========== VALIDATION =========="
)

for name, passed in checks.items():

    print(

        f"[{'PASS' if passed else 'FAIL'}] "

        f"{name}"

    )


# ============================================================
# 13. PRINT STATISTICAL SUMMARY
# ============================================================

print(
    "\n========== STATISTICAL SUMMARY =========="
)

print(

    statistical_summary.to_string(
        index=False
    )

)


# ============================================================
# 14. PRINT SUBJECT DESCRIPTIVE SUMMARY
# ============================================================

print(
    "\n========== SUBJECT DESCRIPTIVE SUMMARY =========="
)

print(

    subject_summary.to_string(
        index=False
    )

)


# ============================================================
# 15. PRINT INDIVIDUAL CHANNEL RESULTS
# ============================================================

print(
    "\n========== CHANNEL RESULTS =========="
)

for feature in FEATURES:

    print(
        f"\nFeature: {feature}"
    )

    feature_results = results_df[
        results_df["feature"] == feature
    ]

    for _, row in feature_results.iterrows():

        print(

            f"CH{int(row['channel']):02d} | "

            f"Adjusted p="
            f"{row['p_adjusted_BH']:.8f} | "

            f"Kendall W="
            f"{row['kendall_W']:.4f} | "

            f"Significant="
            f"{row['significant']}"

        )


# ============================================================
# 16. FINAL RESULT
# ============================================================

print(
    "\n========== FINAL RESULT =========="
)

print(
    f"Friedman results: {output_file}"
)

print(
    f"Subject summary: {subject_output}"
)

print(
    f"Statistical summary: {summary_output}"
)


if all(checks.values()):

    print(
        "\nOVERALL RESULT: ALL VALIDATION CHECKS PASSED"
    )

else:

    print(
        "\nOVERALL RESULT: VALIDATION FAILED"
    )


print(
    "\nStatistical analysis completed."
)


# ============================================================
# 17. SCIENTIFIC LIMITATION
# ============================================================

print(
    "\nIMPORTANT: Only five subjects were analysed."
)

print(
    "Friedman chi-square p-values are approximate."
)

print(
    "Interpret statistical findings as exploratory."
)

print(
    "Significance does not establish population-level "
    "generalization or causation."
)

