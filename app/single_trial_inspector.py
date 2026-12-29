"""Streamlit Single-Trial Inspector (v2) — All 40 NinaPro DB2 E1 Subjects.

Features:
  - Supports all 40 subjects from src/config.py (S1..S40)
  - Distinguishes raw softmax probability from temperature-scaled calibrated confidence
  - Interactive confidence rejection threshold with Rest fallback (from rest_and_rejection.py)
  - Per-class confusion matrix and precision/recall/F1 table
  - Works out of the box with synthetic fallback data if per-subject .npz files are not yet exported
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
PHASE4_DIR = REPO_ROOT / "src" / "05_phase4_eval"
if str(PHASE4_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE4_DIR))

from src import config
from rest_and_rejection import (
    N_CLASSES_WITH_REST,
    REST_CLASS_ID,
    evaluate_rejection_curve,
    predict_with_rejection,
    softmax,
)

CLASS_NAMES = ["Rest (0)"] + [f"M{i} ({i})" for i in range(1, config.N_CLASSES + 1)]


# ---------------------------------------------------------------------------
# Data loading (real .npz when present, deterministic synthetic fallback)
# ---------------------------------------------------------------------------
def load_subject_predictions(subject: str, data_dir: Path) -> tuple[dict[str, np.ndarray], str]:
    """Load logits, ground-truth labels, and trial IDs for one subject.

    Expected .npz keys:
        logits:    (N_windows, 18) unscaled model logits (0=Rest, 1..17=M1..M17)
        y:         (N_windows,) ground-truth class labels in 0..17
        trial_id:  (N_windows,) integer/string trial identifier
    """
    npz_path = data_dir / f"{subject}_eval_logits.npz"
    if npz_path.exists():
        data = np.load(npz_path)
        return (
            {
                "logits": data["logits"].astype(np.float64),
                "y": data["y"].astype(int),
                "trial_id": data["trial_id"],
            },
            f"Real file: {npz_path.name}",
        )

    # Deterministic synthetic fallback so the inspector is immediately usable
    seed_offset = int(subject.lstrip("S"))
    rng = np.random.default_rng(config.RANDOM_SEED + seed_offset)
    n_trials = config.N_TRIALS_PER_SUBJECT
    windows_per_trial = 10
    n_windows = n_trials * windows_per_trial

    trial_labels = np.repeat(np.arange(1, config.N_CLASSES + 1), config.N_REPS)
    trial_ids = np.repeat(np.arange(1, n_trials + 1), windows_per_trial)
    y = np.repeat(trial_labels, windows_per_trial)

    logits = rng.normal(0.0, 1.0, size=(n_windows, N_CLASSES_WITH_REST))
    for i in range(n_windows):
        # Slightly overconfident logits (~70% top-1 accuracy) to demonstrate calibration
        logits[i, y[i]] += rng.normal(2.2, 1.2)

    return (
        {"logits": logits, "y": y, "trial_id": trial_ids},
        "Synthetic preview (export *_eval_logits.npz for real model outputs)",
    )


def main() -> None:
    st.set_page_config(page_title="NinaPro DB2 E1 Trial Inspector", layout="wide")
    st.title("NinaPro DB2 E1 — Single-Trial Inspector (40 Subjects)")

    # -----------------------------------------------------------------------
    # Sidebar controls
    # -----------------------------------------------------------------------
    st.sidebar.header("Configuration")
    subject = st.sidebar.selectbox("Subject", options=list(config.ALL_SUBJECTS), index=0)
    data_dir = Path(
        st.sidebar.text_input(
            "Predictions directory",
            value=str(config.RESULTS_DIR / "eval_logits"),
        )
    )
    temperature = st.sidebar.slider(
        "Calibration temperature (T)",
        min_value=0.5,
        max_value=4.0,
        value=1.5,
        step=0.1,
        help="T > 1 softens overconfident raw softmax probabilities into calibrated confidence.",
    )
    threshold = st.sidebar.slider(
        "Rejection threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.60,
        step=0.05,
        help="Windows with calibrated confidence below this threshold are rejected (mapped to Rest).",
    )
    fallback_mode = st.sidebar.radio(
        "Confusion matrix view",
        options=["Rejected -> Rest (0)", "Raw calibrated argmax"],
        index=0,
    )

    payload, source_note = load_subject_predictions(subject, data_dir)
    st.caption(f"**{subject}** | {source_note} | FS={config.FS} Hz, W={config.WIN_SIZE}, stride={config.STRIDE}")

    logits = payload["logits"]
    y_true = payload["y"]
    trial_ids = payload["trial_id"]

    # Raw probability (T=1.0) vs calibrated confidence (T=temperature)
    raw_probs = softmax(logits, temperature=1.0)
    cal_probs = softmax(logits, temperature=temperature)

    preds_rej, cal_conf, rejected_mask = predict_with_rejection(
        cal_probs, threshold=threshold, fallback_to_rest=True
    )
    raw_conf = np.max(raw_probs, axis=1)
    cal_argmax = np.argmax(cal_probs, axis=1)

    # -----------------------------------------------------------------------
    # Top summary metrics
    # -----------------------------------------------------------------------
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Windows", f"{len(y_true)}")
    col2.metric("Mean Raw Prob", f"{raw_conf.mean():.3f}")
    col3.metric("Mean Calibrated Conf", f"{cal_conf.mean():.3f}")
    col4.metric("Rejected Rate", f"{rejected_mask.mean():.1%}")

    # -----------------------------------------------------------------------
    # 1. Single-Trial Inspection
    # -----------------------------------------------------------------------
    st.subheader("1. Single-Trial Inspection")
    unique_trials = np.unique(trial_ids)
    selected_trial = st.selectbox("Select Trial ID", options=unique_trials, index=0)
    t_mask = trial_ids == selected_trial
    t_true = int(np.bincount(y_true[t_mask]).argmax())

    t_raw_mean = raw_probs[t_mask].mean(axis=0)
    t_cal_mean = cal_probs[t_mask].mean(axis=0)
    t_raw_top = float(np.max(t_raw_mean))
    t_cal_top = float(np.max(t_cal_mean))
    t_pred = int(np.argmax(t_cal_mean))
    t_status = "ACCEPTED" if t_cal_top >= threshold else f"REJECTED -> Rest ({REST_CLASS_ID})"

    tc1, tc2, tc3, tc4 = st.columns(4)
    tc1.metric("True Class", CLASS_NAMES[t_true])
    tc2.metric("Predicted Class", CLASS_NAMES[t_pred])
    tc3.metric("Trial Raw vs Cal Conf", f"{t_raw_top:.3f} vs {t_cal_top:.3f}")
    tc4.metric("Decision", t_status)

    prob_df = pd.DataFrame(
        {
            "Class": CLASS_NAMES,
            "Raw Probability (T=1.0)": t_raw_mean,
            f"Calibrated Confidence (T={temperature:.1f})": t_cal_mean,
        }
    ).set_index("Class")
    st.bar_chart(prob_df)

    # -----------------------------------------------------------------------
    # 2. Rejection Curve Summary
    # -----------------------------------------------------------------------
    st.subheader("2. Confidence Rejection Sweep")
    curve = evaluate_rejection_curve(cal_probs, y_true)
    st.dataframe(pd.DataFrame(curve), use_container_width=True, hide_index=True)

    # -----------------------------------------------------------------------
    # 3. Per-Class Confusion Matrix & Report
    # -----------------------------------------------------------------------
    st.subheader("3. Per-Class Confusion Matrix & Metrics")
    y_eval_pred = preds_rej if fallback_mode == "Rejected -> Rest (0)" else cal_argmax
    present_labels = sorted(set(np.unique(y_true)).union(set(np.unique(y_eval_pred))))
    present_names = [CLASS_NAMES[i] for i in present_labels]

    cm = confusion_matrix(y_true, y_eval_pred, labels=present_labels)
    cm_df = pd.DataFrame(cm, index=present_names, columns=present_names)
    st.dataframe(cm_df, use_container_width=True)

    report_dict = classification_report(
        y_true,
        y_eval_pred,
        labels=present_labels,
        target_names=present_names,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).T.round(4)
    st.dataframe(report_df, use_container_width=True)


if __name__ == "__main__":
    main()
