from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

BOUNDARIES_CSV = Path("results/CSV/multisubject_trial_boundaries.csv")
NPY_DIR = Path("data/processed/filtered_npy")

FS = 2000           # Sampling rate (Hz)
WIN_LEN = 400       # 200 ms window
STEP = 100          # 50 ms stride (75% overlap)


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str:
    cols_lower = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in cols_lower:
            return cols_lower[name.lower()]
    raise KeyError(
        f"Could not find any of {candidates} in columns: {list(df.columns)}"
    )


def build_window_dataset(
    boundaries_csv: Path = BOUNDARIES_CSV,
    npy_dir: Path = NPY_DIR,
    win_len: int = WIN_LEN,
    step: int = STEP,
):
    """Return X (N, 12, win_len), y (N,), subjects (N,), label_map.

    Applies per-subject, per-channel z-score normalization directly on each
    subject's continuous recording (unsupervised, no label leakage) to remove
    cross-subject electrode amplitude/gain mismatch.
    """
    df = pd.read_csv(boundaries_csv)

    subj_col = _find_col(df, ["subject", "subject_id", "subj"])
    label_col = _find_col(df, ["stimulus", "movement", "label", "class"])
    start_col = _find_col(df, ["start_idx", "start_sample", "start"])
    end_col = _find_col(df, ["end_idx", "end_sample", "end"])

    # Load and independently normalize each subject's recording
    emg_cache = {}
    for s in range(1, 6):
        path = npy_dir / f"S{s}_E1_filtered.npy"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}")
        sig = np.load(path).astype(np.float32)  # (T, 12)
        mean = sig.mean(axis=0, keepdims=True)
        std = sig.std(axis=0, keepdims=True) + 1e-6
        emg_cache[s] = (sig - mean) / std

    unique_labels = sorted(df[label_col].unique())
    label_to_idx = {lbl: idx for idx, lbl in enumerate(unique_labels)}

    X_list, y_list, s_list = [], [], []

    for _, row in df.iterrows():
        raw_subj = row[subj_col]
        subj = int(str(raw_subj).upper().replace("S", "").strip())
        if subj not in emg_cache:
            continue

        start = int(row[start_col])
        end = int(row[end_col])
        label = label_to_idx[row[label_col]]

        sig = emg_cache[subj]
        if end > sig.shape[0] or (end - start) < win_len:
            continue

        for t in range(start, end - win_len + 1, step):
            X_list.append(sig[t : t + win_len].T)  # (12, win_len)
            y_list.append(label)
            s_list.append(subj)

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)
    subjects = np.array(s_list, dtype=np.int64)
    return X, y, subjects, label_to_idx


class EMGWindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


def make_loso_loaders(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    test_subject: int,
    batch_size: int = 256,
):
    """Strict LOSO split (already per-subject normalized)."""
    train_mask = subjects != test_subject
    test_mask = subjects == test_subject

    train_loader = DataLoader(
        EMGWindowDataset(X[train_mask], y[train_mask]),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        EMGWindowDataset(X[test_mask], y[test_mask]),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader