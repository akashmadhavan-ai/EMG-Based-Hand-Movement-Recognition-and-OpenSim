"""Basic pytest suite for pipeline config, preprocessing math, and evaluation."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import config


def count_windows(n_samples: int, win_size: int = config.WIN_SIZE, stride: int = config.STRIDE) -> int:
    if n_samples < win_size:
        return 0
    return (n_samples - win_size) // stride + 1


def extract_trial_segments(restimulus: np.ndarray) -> list[tuple[int, int]]:
    labels = restimulus.reshape(-1).astype(int)
    nonzero = (labels > 0).astype(int)
    starts = np.where(np.diff(np.concatenate(([0], nonzero))) == 1)[0]
    ends = np.where(np.diff(np.concatenate((nonzero, [0]))) == -1)[0] + 1
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def zscore_per_subject(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    return (x - mean) / (std + eps)


def test_config_constants():
    assert config.FS == 2000
    assert config.WIN_SIZE == 600
    assert config.STRIDE == 100
    assert config.N_TRIALS_PER_SUBJECT == 102
    assert config.TOTAL_TRIALS == 4080
    assert len(config.ALL_SUBJECTS) == 40
    assert len(config.OUTER_TEST_SUBJECTS) == 8
    assert set(config.OUTER_TEST_SUBJECTS).issubset(set(config.ALL_SUBJECTS))


def test_repo_root_exists():
    assert config.REPO_ROOT.exists()
    assert config.SRC_DIR.is_dir()


def test_count_windows():
    assert count_windows(599) == 0
    assert count_windows(600) == 1
    assert count_windows(700) == 2
    assert count_windows(1000) == 5


def test_extract_trial_segments_no_bool_diff_bug():
    restimulus = np.array([0, 0, 1, 1, 1, 0, 0, 2, 2, 0, 0], dtype=int)
    segments = extract_trial_segments(restimulus)
    assert len(segments) == 2
    assert segments == [(2, 5), (7, 9)]


def test_zscore_per_subject():
    rng = np.random.default_rng(config.RANDOM_SEED)
    x = rng.normal(loc=5.0, scale=3.0, size=(1000, config.N_CHANNELS))
    z = zscore_per_subject(x)
    assert np.allclose(z.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(z.std(axis=0), 1.0, atol=1e-5)


@pytest.mark.skipif(not config.PROVENANCE_CSV.exists(), reason="Provenance CSV not generated yet")
def test_provenance_csv_integrity():
    df = pd.read_csv(config.PROVENANCE_CSV)
    assert len(df) == config.TOTAL_SUBJECTS
    assert df["n_trials"].sum() == config.TOTAL_TRIALS
    assert df["n_windows_w600_s100"].sum() == config.TOTAL_WINDOWS_W600_S100
    assert (df["sha256"].str.len() == 64).all()
    assert df["subject"].nunique() == config.TOTAL_SUBJECTS
