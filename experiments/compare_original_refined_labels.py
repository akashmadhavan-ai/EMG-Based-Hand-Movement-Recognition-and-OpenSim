import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from pathlib import Path

# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATA_FILE = Path(__file__).resolve().parents[1] / "datasets" / "raw" / "S1_E1_A1.mat"

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR.mkdir(exist_ok=True)

FS = 2000
PLOT_DURATION = 30  # seconds


# --------------------------------------------------
# Load labels
# --------------------------------------------------

print("Loading NinaPro labels...")

data = loadmat(
    DATA_FILE,
    variable_names=[
        "stimulus",
        "restimulus",
        "repetition",
        "rerepetition"
    ],
    squeeze_me=True
)

stimulus = np.asarray(data["stimulus"])
restimulus = np.asarray(data["restimulus"])
repetition = np.asarray(data["repetition"])
rerepetition = np.asarray(data["rerepetition"])

print("\nDataset information")
print("-------------------")
print(f"Total samples: {len(stimulus):,}")
print(f"Duration: {len(stimulus) / FS:.2f} seconds")


# --------------------------------------------------
# Compare unique labels
# --------------------------------------------------

def show_label_counts(name, labels):
    print(f"\n{name}")
    print("-" * 30)

    values, counts = np.unique(labels, return_counts=True)

    for value, count in zip(values, counts):
        duration = count / FS

        print(
            f"Label {value:2}: "
            f"{count:9,} samples | "
            f"{duration:8.3f} seconds"
        )


show_label_counts("Original stimulus", stimulus)
show_label_counts("Refined restimulus", restimulus)

show_label_counts("Original repetition", repetition)
show_label_counts("Refined rerepetition", rerepetition)


# --------------------------------------------------
# Compare mismatched samples
# --------------------------------------------------

stimulus_diff = np.sum(stimulus != restimulus)
repetition_diff = np.sum(repetition != rerepetition)

print("\nLabel comparison")
print("----------------")
print(
    f"Different movement-label samples: "
    f"{stimulus_diff:,} "
    f"({stimulus_diff / len(stimulus) * 100:.3f}%)"
)

print(
    f"Different repetition-label samples: "
    f"{repetition_diff:,} "
    f"({repetition_diff / len(repetition) * 100:.3f}%)"
)


# --------------------------------------------------
# Find label transitions
# --------------------------------------------------

def show_transitions(name, labels, limit=40):
    changes = np.where(labels[1:] != labels[:-1])[0] + 1

    print(f"\n{name} transitions")
    print("-" * 50)

    for index in changes[:limit]:
        print(
            f"Time: {index / FS:8.3f}s | "
            f"Sample: {index:9,} | "
            f"{labels[index - 1]} -> {labels[index]}"
        )

    print(f"\nTotal transitions: {len(changes)}")


show_transitions("Original stimulus", stimulus)
show_transitions("Refined restimulus", restimulus)

show_transitions("Original repetition", repetition)
show_transitions("Refined rerepetition", rerepetition)


# --------------------------------------------------
# Plot original vs refined labels
# --------------------------------------------------

samples = min(
    int(PLOT_DURATION * FS),
    len(stimulus)
)

time = np.arange(samples) / FS

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

axes[0].step(
    time,
    stimulus[:samples],
    where="post",
    label="Original stimulus"
)

axes[0].step(
    time,
    restimulus[:samples],
    where="post",
    label="Refined restimulus",
    alpha=0.8
)

axes[0].set_title("Original vs Refined Movement Labels")
axes[0].set_ylabel("Movement label")
axes[0].legend()
axes[0].grid(True)

axes[1].step(
    time,
    repetition[:samples],
    where="post",
    label="Original repetition"
)

axes[1].step(
    time,
    rerepetition[:samples],
    where="post",
    label="Refined rerepetition",
    alpha=0.8
)

axes[1].set_title("Original vs Refined Repetition Labels")
axes[1].set_xlabel("Time (seconds)")
axes[1].set_ylabel("Repetition")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

output_file = RESULTS_DIR / "original_vs_refined_labels.png"

plt.savefig(output_file, dpi=150)
plt.show()

print(f"\nPlot saved: {output_file}")

print("\nComparison completed.")