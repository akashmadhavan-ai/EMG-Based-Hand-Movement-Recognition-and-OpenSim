"""Centralized configuration for the OpenSim / NinaPro DB2 E1 pipeline."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Repository paths (relative, OS-independent)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
RESULTS_DIR = REPO_ROOT / "results"
DATASETS_DIR = REPO_ROOT / "datasets"
RAW_DIR = DATASETS_DIR / "raw"
MODELS_DIR = REPO_ROOT / "models"

PROVENANCE_CSV = RESULTS_DIR / "ninapro_db2_e1_provenance.csv"
M8_PAIRED_SCORES_CSV = RESULTS_DIR / "m8_paired_subject_scores.csv"
PHASE4_CHECKSUMS_TXT = RESULTS_DIR / "phase4_sha256_checksums.txt"

# ---------------------------------------------------------------------------
# NinaPro DB2 Exercise 1 dataset constants
# ---------------------------------------------------------------------------
FS = 2000                  # Sampling frequency (Hz)
N_CHANNELS = 12            # sEMG electrode channels
N_CLASSES = 17             # Exercise 1 movement classes (M1..M17)
N_REPS = 6                 # Repetitions per movement per subject
N_TRIALS_PER_SUBJECT = N_CLASSES * N_REPS  # 102 trials/subject
TOTAL_SUBJECTS = 40
TOTAL_TRIALS = TOTAL_SUBJECTS * N_TRIALS_PER_SUBJECT  # 4,080 trials
TOTAL_WINDOWS_W600_S100 = 352_418

ALL_SUBJECTS = tuple(f"S{i}" for i in range(1, TOTAL_SUBJECTS + 1))
OUTER_TEST_SUBJECTS = ("S1", "S6", "S11", "S16", "S21", "S26", "S31", "S36")

# ---------------------------------------------------------------------------
# Signal preprocessing & windowing
# ---------------------------------------------------------------------------
BANDPASS_LOW_HZ = 20.0
BANDPASS_HIGH_HZ = 450.0
FILTER_ORDER = 4

WIN_SIZE = 600             # 300 ms at 2000 Hz
STRIDE = 100               # 50 ms at 2000 Hz (500-sample overlap)

# ---------------------------------------------------------------------------
# Evaluation & statistics
# ---------------------------------------------------------------------------
ALPHA = 0.05
N_BOOTSTRAP = 10_000
RANDOM_SEED = 42
