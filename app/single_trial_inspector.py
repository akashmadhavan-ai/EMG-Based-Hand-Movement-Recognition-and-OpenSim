import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

# Allow importing canonical label map from configs/
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.ninapro_db2_e1_labels import NINAPRO_DB2_E1_LABELS, class_idx_to_name

# =============================================================================
# Config (Matches Stage 2 Protocol)
# =============================================================================
NPY_DIR = ROOT / "data/processed/filtered_npy"
BOUNDARIES_CSV = ROOT / "results/CSV/multisubject_trial_boundaries.csv"

SUBJECTS = [1, 2, 3, 4, 5]
NUM_CLASSES = 17
WINDOW_SIZE = 400
STEP_SIZE = 100
TEST_REPS = [4, 5, 6]
CALIB_REPS = [1, 2, 3]  # k = 3
FS_HZ = 2000


def parse_subject_id(val) -> int:
    s = str(val).strip().upper()
    return int(s[1:]) if s.startswith("S") else int(s)


def parse_label_id(val) -> int:
    s = str(val).strip().upper()
    return int(s[1:]) - 1 if s.startswith("M") else int(s) - 1


def find_col(df: pd.DataFrame, candidates):
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise KeyError(f"None of {candidates} found in {BOUNDARIES_CSV}. Available: {list(df.columns)}")


def extract_rms_mav(X_np: np.ndarray) -> np.ndarray:
    """X_np shape: (N, C, W) -> (N, 2*C)"""
    rms = np.sqrt(np.mean(X_np ** 2, axis=2) + 1e-8)
    mav = np.mean(np.abs(X_np), axis=2)
    return np.concatenate([rms, mav], axis=1)


@st.cache_data(show_spinner="Loading sEMG trials...")
def load_dataset():
    df = pd.read_csv(BOUNDARIES_CSV)
    subj_col = find_col(df, ["subject", "subject_id", "subj"])
    start_col = find_col(df, ["start_idx", "start", "start_sample", "onset"])
    end_col = find_col(df, ["end_idx", "end", "end_sample", "offset"])
    lbl_col = find_col(df, ["label", "movement", "class", "gesture", "movement_id"])
    rep_col = find_col(df, ["rep", "repetition", "trial", "trial_id"])

    trials = []
    for s in SUBJECTS:
        sig = np.load(NPY_DIR / f"S{s}_E1_filtered.npy").astype(np.float32)
        if sig.shape[0] == 12 and sig.shape[1] != 12:
            sig = sig.T  # (T, C)

        sub_df = df[df[subj_col].apply(parse_subject_id) == s].reset_index(drop=True)
        for _, row in sub_df.iterrows():
            start_i = int(row[start_col])
            end_i = min(int(row[end_col]), sig.shape[0])
            label_0 = parse_label_id(row[lbl_col])
            if label_0 < 0 or label_0 >= NUM_CLASSES:
                continue
            rep_val = int(row[rep_col])
            seg = sig[start_i:end_i]
            if seg.shape[0] < WINDOW_SIZE:
                continue

            wins = [
                seg[w:w + WINDOW_SIZE].T
                for w in range(0, seg.shape[0] - WINDOW_SIZE + 1, STEP_SIZE)
            ]
            trials.append({
                "subject": s,
                "label_0": label_0,
                "movement_id": label_0 + 1,
                "rep": rep_val,
                "segment": seg,                # (T_seg, 12) for plotting
                "windows": np.stack(wins, 0),  # (N_w, 12, 400)
            })
    return trials


@st.cache_resource(show_spinner="Fitting k=3 Random Forest for selected subject...")
def fit_subject_rf(test_s: int, _trials):
    inner_val_s = 2 if test_s == 1 else 1
    train_s = [s for s in SUBJECTS if s != test_s and s != inner_val_s]

    X_tr_raw = np.concatenate([t["windows"] for t in _trials if t["subject"] in train_s], axis=0)
    y_tr = np.concatenate([np.full(len(t["windows"]), t["label_0"]) for t in _trials if t["subject"] in train_s])

    # Strict train-only Z-score normalization (matches Stage 2)
    mean = X_tr_raw.mean(axis=(0, 2), keepdims=True)
    std = X_tr_raw.std(axis=(0, 2), keepdims=True) + 1e-8

    X_tr_norm = (X_tr_raw - mean) / std
    F_tr = extract_rms_mav(X_tr_norm)

    # Add k=3 calibration reps from the test subject
    X_cal_raw = np.concatenate(
        [t["windows"] for t in _trials if t["subject"] == test_s and t["rep"] in CALIB_REPS], axis=0
    )
    y_cal = np.concatenate(
        [np.full(len(t["windows"]), t["label_0"]) for t in _trials if t["subject"] == test_s and t["rep"] in CALIB_REPS]
    )
    F_cal = extract_rms_mav((X_cal_raw - mean) / std)

    F_fit = np.vstack([F_tr, F_cal])
    y_fit = np.concatenate([y_tr, y_cal])

    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(F_fit, y_fit)
    return clf, mean, std, train_s, inner_val_s


# =============================================================================
# Streamlit UI
# =============================================================================
st.set_page_config(page_title="MyoAudit Single-Trial Inspector", layout="wide")
st.title("MyoAudit: Single-Trial sEMG Inspector")
st.caption("NinaPro DB2 Exercise 1 | Held-out repetitions {4, 5, 6} | Random Forest (RMS+MAV, k=3 calibration)")

trials = load_dataset()

col_s1, col_s2, col_s3 = st.columns(3)
with col_s1:
    sel_subj = st.selectbox("Test Subject", SUBJECTS, format_func=lambda s: f"S{s}")
with col_s2:
    sel_mov = st.selectbox(
        "Movement (1–17)",
        list(range(1, 18)),
        format_func=lambda m: f"M{m}: {NINAPRO_DB2_E1_LABELS[m]}",
    )
with col_s3:
    sel_rep = st.selectbox("Held-Out Repetition", TEST_REPS)

match = [t for t in trials if t["subject"] == sel_subj and t["movement_id"] == sel_mov and t["rep"] == sel_rep]
if not match:
    st.warning("No trial found for this combination.")
    st.stop()

trial = match[0]
clf, mean, std, train_s, inner_val_s = fit_subject_rf(sel_subj, trials)

# Predict across windows and average class probabilities
F_trial = extract_rms_mav((trial["windows"] - mean) / std)
probs = clf.predict_proba(F_trial).mean(axis=0)
pred_idx = int(np.argmax(probs))
true_idx = trial["label_0"]
is_correct = pred_idx == true_idx

st.markdown("---")
m1, m2, m3 = st.columns(3)
m1.metric("True Movement", f"M{true_idx + 1}", class_idx_to_name(true_idx))
m2.metric("Predicted (RF, k=3)", f"M{pred_idx + 1}", class_idx_to_name(pred_idx))
m3.metric("Status", "CORRECT" if is_correct else "ERROR", f"Confidence: {probs[pred_idx]:.1%}")

st.caption(
    f"Split: TRAIN={[f'S{x}' for x in train_s]} | VAL=S{inner_val_s} | TEST=S{sel_subj} "
    f"(Z-score fit strictly on TRAIN; k=3 uses reps {CALIB_REPS})"
)

left, right = st.columns([1.45, 1.0])

with left:
    st.subheader("Filtered 12-Channel sEMG Waveform (20–450 Hz)")
    seg = trial["segment"]
    t_axis = np.arange(seg.shape[0]) / FS_HZ
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=120)
    offset_step = float(np.std(seg) * 5.0 + 1e-6)
    for ch in range(seg.shape[1]):
        ax.plot(t_axis, seg[:, ch] + ch * offset_step, linewidth=0.6, color="#0f766e")
    ax.set_yticks([ch * offset_step for ch in range(seg.shape[1])])
    ax.set_yticklabels([f"CH{ch + 1}" for ch in range(seg.shape[1])])
    ax.set_xlabel("Time (seconds)")
    ax.set_title(f"S{sel_subj} · M{sel_mov} ({NINAPRO_DB2_E1_LABELS[sel_mov]}) · Rep {sel_rep}")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    st.pyplot(fig)

with right:
    st.subheader("Top-5 Predicted Classes")
    top5 = np.argsort(probs)[::-1][:5]
    top_labels = [f"M{i + 1}: {class_idx_to_name(int(i))}" for i in top5][::-1]
    top_vals = (probs[top5] * 100)[::-1]
    bar_colors = ["#0f766e" if i == true_idx else "#64748b" for i in top5][::-1]

    fig2, ax2 = plt.subplots(figsize=(5.5, 4.0), dpi=120)
    ax2.barh(top_labels, top_vals, color=bar_colors)
    ax2.set_xlabel("Mean Window Probability (%)")
    ax2.set_xlim(0, 100)
    ax2.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    st.pyplot(fig2)
