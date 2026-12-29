from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from scipy.io import loadmat

RAW_DIR = Path(__file__).resolve().parents[1] / "datasets" / "raw"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
CSV_DIR = RESULTS_DIR / "CSV"
CSV_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SUBJECTS = range(1, 6)
EXPECTED_MOVEMENTS = set(range(1, 18))
EXPECTED_REPETITIONS = set(range(1, 7))
FS = 2000


def extract_trials(restimulus, rerepetition):

    active = restimulus > 0

    padded = np.concatenate(([False], active, [False]))
    changes = np.diff(padded.astype(int))

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    trials = []

    for start, end in zip(starts, ends):

        movement_values = restimulus[start:end]
        repetition_values = rerepetition[start:end]

        movement_counts = Counter(movement_values.tolist())
        repetition_counts = Counter(repetition_values.tolist())

        movement = movement_counts.most_common(1)[0][0]
        repetition = repetition_counts.most_common(1)[0][0]

        duration = (end - start) / FS

        trials.append({
            "start_sample": int(start),
            "end_sample": int(end),
            "movement": int(movement),
            "repetition": int(repetition),
            "samples": int(end - start),
            "duration_seconds": duration,
            "movement_consistent": len(movement_counts) == 1,
            "repetition_consistent": len(repetition_counts) == 1,
        })

    return trials


all_trials = []
subject_summaries = []

for subject_id in SUBJECTS:

    filename = f"S{subject_id}_E1_A1.mat"
    filepath = RAW_DIR / filename

    print(f"\nProcessing {filename}")

    if not filepath.exists():
        print("[ERROR] File not found")
        continue

    data = loadmat(
        filepath,
        variable_names=["restimulus", "rerepetition"]
    )

    restimulus = np.asarray(data["restimulus"]).ravel()
    rerepetition = np.asarray(data["rerepetition"]).ravel()

    if len(restimulus) != len(rerepetition):
        print("[ERROR] Label arrays have different lengths")
        continue

    trials = extract_trials(restimulus, rerepetition)

    subject_pairs = [
        (t["movement"], t["repetition"])
        for t in trials
    ]

    expected_pairs = {
        (m, r)
        for m in EXPECTED_MOVEMENTS
        for r in EXPECTED_REPETITIONS
    }

    actual_pairs = set(subject_pairs)

    missing_pairs = expected_pairs - actual_pairs
    unexpected_pairs = actual_pairs - expected_pairs

    duplicate_pairs = [
        pair for pair, count in Counter(subject_pairs).items()
        if count > 1
    ]

    movement_errors = sum(
        not t["movement_consistent"] for t in trials
    )

    repetition_errors = sum(
        not t["repetition_consistent"] for t in trials
    )

    durations = [t["duration_seconds"] for t in trials]

    for trial_number, trial in enumerate(trials, start=1):

        all_trials.append({
            "subject": f"S{subject_id}",
            "trial_number": trial_number,
            **trial
        })

    passed = (
        len(trials) == 102
        and len(missing_pairs) == 0
        and len(unexpected_pairs) == 0
        and len(duplicate_pairs) == 0
        and movement_errors == 0
        and repetition_errors == 0
    )

    subject_summaries.append({
        "subject": f"S{subject_id}",
        "total_trials": len(trials),
        "expected_trials": 102,
        "missing_pairs": len(missing_pairs),
        "unexpected_pairs": len(unexpected_pairs),
        "duplicate_pairs": len(duplicate_pairs),
        "movement_inconsistencies": movement_errors,
        "repetition_inconsistencies": repetition_errors,
        "mean_duration_seconds": np.mean(durations) if durations else np.nan,
        "std_duration_seconds": np.std(durations) if durations else np.nan,
        "min_duration_seconds": np.min(durations) if durations else np.nan,
        "max_duration_seconds": np.max(durations) if durations else np.nan,
        "validation_status": "PASS" if passed else "FAIL"
    })

    print(f"Detected trials: {len(trials)}")
    print(f"Missing movement-repetition pairs: {len(missing_pairs)}")
    print(f"Duplicate pairs: {len(duplicate_pairs)}")
    print(f"Movement inconsistencies: {movement_errors}")
    print(f"Repetition inconsistencies: {repetition_errors}")
    print(f"Mean trial duration: {np.mean(durations):.3f} seconds")
    print(f"Validation: {'PASS' if passed else 'FAIL'}")


# Save detailed trial boundaries
trial_df = pd.DataFrame(all_trials)

trial_output = CSV_DIR / "multisubject_trial_boundaries.csv"
trial_df.to_csv(trial_output, index=False)

# Save subject-level validation summary
summary_df = pd.DataFrame(subject_summaries)

summary_output = (
    CSV_DIR / "multisubject_trial_boundary_validation.csv"
)

summary_df.to_csv(summary_output, index=False)

print("\n========== FINAL VALIDATION ==========")
print(summary_df.to_string(index=False))

print(f"\nTrial boundaries saved: {trial_output}")
print(f"Validation summary saved: {summary_output}")

if len(summary_df) == len(SUBJECTS) and (
    summary_df["validation_status"] == "PASS"
).all():
    print("\nOVERALL RESULT: ALL SUBJECTS PASSED")
else:
    print("\nOVERALL RESULT: REVIEW FAILED SUBJECTS")