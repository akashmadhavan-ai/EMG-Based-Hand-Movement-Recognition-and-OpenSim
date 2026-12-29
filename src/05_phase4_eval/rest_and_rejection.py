"""Explicit Rest/No-Movement class and softmax confidence rejection helpers.

Uses centralized constants from src/config.py (N_CLASSES = 17 movements).
With the explicit Rest class added:
    0     = Rest / No-Movement
    1..17 = NinaPro DB2 E1 movements M1..M17
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import config

REST_CLASS_ID = 0
N_CLASSES_WITH_REST = config.N_CLASSES + 1  # 18 classes: 0 (Rest) + 1..17 (Movements)
REJECT_CODE = -1


def remap_labels_with_rest(raw_restimulus: np.ndarray) -> np.ndarray:
    """Keep 0 as Rest and ensure movement labels are in 1..17."""
    labels = np.asarray(raw_restimulus, dtype=int).reshape(-1)
    if np.any(labels < 0) or np.any(labels > config.N_CLASSES):
        raise ValueError(f"Expected labels in 0..{config.N_CLASSES}, got [{labels.min()}, {labels.max()}]")
    return labels


def softmax(logits: np.ndarray, axis: int = -1, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax with optional temperature scaling."""
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-8)
    shifted = scaled - np.max(scaled, axis=axis, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=axis, keepdims=True)


def predict_with_rejection(
    probs: np.ndarray,
    threshold: float = 0.65,
    fallback_to_rest: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply confidence rejection to softmax probabilities.

    Args:
        probs: Array of shape (N, C) with class probabilities.
        threshold: Minimum max-probability required to accept a prediction.
        fallback_to_rest: If True, rejected predictions become REST_CLASS_ID (0);
                          otherwise they become REJECT_CODE (-1).

    Returns:
        preds: (N,) predicted class IDs after rejection.
        conf: (N,) max softmax probability per sample.
        rejected: (N,) boolean mask where True means prediction was rejected.
    """
    probs = np.asarray(probs, dtype=np.float64)
    conf = np.max(probs, axis=1)
    raw_preds = np.argmax(probs, axis=1)
    rejected = conf < threshold

    fallback = REST_CLASS_ID if fallback_to_rest else REJECT_CODE
    preds = np.where(rejected, fallback, raw_preds)
    return preds, conf, rejected


def evaluate_rejection_curve(
    probs: np.ndarray,
    y_true: np.ndarray,
    thresholds: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> list[dict[str, float]]:
    """Sweep confidence thresholds and report coverage, rejection rate, and F1.

    Reports:
      - macro_f1_accepted: Macro-F1 computed only on accepted (non-rejected) samples.
      - macro_f1_with_rest_fallback: Macro-F1 when rejected samples default to Rest (0).
    """
    y_true = np.asarray(y_true, dtype=int)
    results = []
    for thr in thresholds:
        preds_rej, _, rejected = predict_with_rejection(probs, threshold=thr, fallback_to_rest=False)
        preds_rest, _, _ = predict_with_rejection(probs, threshold=thr, fallback_to_rest=True)

        accepted = ~rejected
        rejection_rate = float(np.mean(rejected))
        coverage = 1.0 - rejection_rate

        f1_accepted = (
            float(f1_score(y_true[accepted], preds_rej[accepted], average="macro", zero_division=0))
            if np.any(accepted)
            else 0.0
        )
        f1_fallback = float(f1_score(y_true, preds_rest, average="macro", zero_division=0))

        results.append(
            {
                "threshold": float(thr),
                "coverage": coverage,
                "rejection_rate": rejection_rate,
                "macro_f1_accepted": f1_accepted,
                "macro_f1_with_rest_fallback": f1_fallback,
                "n_accepted": int(np.sum(accepted)),
                "n_total": int(len(y_true)),
            }
        )
    return results


if __name__ == "__main__":
    rng = np.random.default_rng(config.RANDOM_SEED)
    dummy_logits = rng.normal(0.0, 1.5, size=(200, N_CLASSES_WITH_REST))
    dummy_labels = rng.integers(0, N_CLASSES_WITH_REST, size=200)
    dummy_probs = softmax(dummy_logits)

    curve = evaluate_rejection_curve(dummy_probs, dummy_labels)
    print(f"Smoke test OK | classes={N_CLASSES_WITH_REST} (0=Rest, 1..{config.N_CLASSES}=Movements)")
    for row in curve:
        print(
            f"  thr={row['threshold']:.1f} | coverage={row['coverage']:.2%} | "
            f"rej={row['rejection_rate']:.2%} | F1_accepted={row['macro_f1_accepted']:.4f} | "
            f"F1_rest_fallback={row['macro_f1_with_rest_fallback']:.4f}"
        )
