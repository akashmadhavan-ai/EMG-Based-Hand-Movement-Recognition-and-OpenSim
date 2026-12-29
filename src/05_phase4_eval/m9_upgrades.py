"""Drop-in Positional Encoding and Trial-Level Macro-F1 helpers for M9 Transformer."""

import math
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score


class SinusoidalPositionalEncoding(nn.Module):
    """Standard fixed sinusoidal positional encoding for (B, T, D) sequences."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        # Register as buffer so it moves automatically with .to(device)
        self.register_buffer("pe", pe.unsqueeze(0))  # shape: (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input tokens x of shape (batch, seq_len, d_model)."""
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


def evaluate_window_and_trial_f1(
    window_probs: np.ndarray,
    window_labels: np.ndarray,
    trial_ids: np.ndarray,
    average: str = "macro",
) -> dict[str, float]:
    """Compute both window-level and trial-level Macro-F1 from softmax probabilities.

    Args:
        window_probs: Array of shape (N_windows, N_classes) with predicted probabilities.
        window_labels: Array of shape (N_windows,) with ground-truth class indices.
        trial_ids: Array of shape (N_windows,) identifying which trial each window belongs to.
        average: F1 averaging mode (default: "macro").
    """
    window_probs = np.asarray(window_probs, dtype=np.float64)
    window_labels = np.asarray(window_labels, dtype=int)
    trial_ids = np.asarray(trial_ids)

    # 1. Window-level Macro-F1
    win_preds = np.argmax(window_probs, axis=1)
    window_f1 = float(
        f1_score(window_labels, win_preds, average=average, zero_division=0)
    )

    # 2. Trial-level Macro-F1 (mean-pooled probabilities per trial)
    trial_preds = []
    trial_targets = []
    for tid in np.unique(trial_ids):
        mask = trial_ids == tid
        mean_prob = window_probs[mask].mean(axis=0)
        trial_preds.append(int(np.argmax(mean_prob)))
        # Mode of window labels within the trial
        vals, counts = np.unique(window_labels[mask], return_counts=True)
        trial_targets.append(int(vals[np.argmax(counts)]))

    trial_f1 = float(
        f1_score(trial_targets, trial_preds, average=average, zero_division=0)
    )

    return {
        "window_macro_f1": window_f1,
        "trial_macro_f1": trial_f1,
        "n_windows": int(len(window_labels)),
        "n_trials": int(len(trial_targets)),
    }
