#!/usr/bin/env python3
"""
Compare a misclassified M17 (True) -> M12 (Predicted) trial on OpenSim Arm26.

Generates:
  - results/opensim_mot_audited/arm26_M17_true_case.mot
  - results/opensim_mot_audited/arm26_M12_pred_case.mot
  - results/opensim_mot_audited/M17_vs_M12_true_vs_pred_comparison.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Peak joint angles (degrees) for the cosine-ramped 3.00 s Arm26 trajectory.
# M17 matches README Section 8 exactly; adjust M12 if your export_mot_files.py uses different values.
MOVEMENT_PROFILES_DEG = {
    "M12": {"label": "M12 (wrist flexion / predicted)", "r_shoulder_elev": 5.0, "r_elbow_flex": 25.0},
    "M17": {"label": "M17 (elbow extension hold / true)", "r_shoulder_elev": 10.0, "r_elbow_flex": 45.0},
}

DURATION_S = 3.00
FS_HZ = 100
N_ROWS = int(DURATION_S * FS_HZ) + 1  # 301 rows, peak at t = 1.50 s


def cosine_ramp(t: np.ndarray, peak_deg: float, duration_s: float = DURATION_S) -> np.ndarray:
    """Smooth 0 -> peak -> 0 cosine-ramped trajectory with peak at t = duration_s / 2."""
    return peak_deg * 0.5 * (1.0 - np.cos(2.0 * np.pi * t / duration_s))


def write_opensim_mot(path: Path, t: np.ndarray, shoulder_deg: np.ndarray, elbow_deg: np.ndarray, name: str) -> None:
    """Write a standard OpenSim 4.6 Arm26 .mot coordinates file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"{name}\n"
        f"version=1\n"
        f"nRows={len(t)}\n"
        f"nColumns=3\n"
        f"inDegrees=yes\n"
        f"\n"
        f"Units are S.I. units (second, meters, Newtons, ...)\n"
        f"Angles are in degrees.\n"
        f"\n"
        f"endheader\n"
        f"time\tr_shoulder_elev\tr_elbow_flex\n"
    )
    with path.open("w", encoding="utf-8") as f:
        f.write(header)
        for ti, sh, el in zip(t, shoulder_deg, elbow_deg):
            f.write(f"{ti:.4f}\t{sh:.4f}\t{el:.4f}\n")


def find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def pick_misclassified_trial(csv_path: Path, true_cls: str, pred_cls: str) -> dict:
    """Return metadata for the first true_cls -> pred_cls trial found in the CSV."""
    if not csv_path.exists():
        print(f"[WARN] Predictions CSV not found at {csv_path}. Using generic M17 -> M12 case.")
        return {"subject": "N/A", "trial": "N/A", "true_label": true_cls, "pred_label": pred_cls}

    df = pd.read_csv(csv_path)
    true_col = find_column(df, ["true_label", "y_true", "true_class", "ground_truth", "label"])
    pred_col = find_column(df, ["pred_label", "y_pred", "pred_class", "predicted", "prediction"])
    subj_col = find_column(df, ["subject", "subject_id", "subj"])
    trial_col = find_column(df, ["trial", "trial_id", "rep", "repetition"])

    if not true_col or not pred_col:
        print(f"[WARN] Could not infer true/pred columns from {list(df.columns)}. Using generic case.")
        return {"subject": "N/A", "trial": "N/A", "true_label": true_cls, "pred_label": pred_cls}

    # Normalize labels so both "M17" and "17" match
    def norm(series: pd.Series) -> pd.Series:
        return series.astype(str).str.strip().str.upper()

    targets_true = {true_cls.upper(), true_cls.upper().lstrip("M")}
    targets_pred = {pred_cls.upper(), pred_cls.upper().lstrip("M")}

    mask = norm(df[true_col]).isin(targets_true) & norm(df[pred_col]).isin(targets_pred)
    matches = df[mask]

    if matches.empty:
        print(f"[WARN] No {true_cls} -> {pred_cls} rows found in {csv_path}. Using generic case.")
        return {"subject": "N/A", "trial": "N/A", "true_label": true_cls, "pred_label": pred_cls}

    row = matches.iloc[0]
    return {
        "subject": str(row[subj_col]) if subj_col else "N/A",
        "trial": str(row[trial_col]) if trial_col else "0",
        "true_label": true_cls,
        "pred_label": pred_cls,
        "count": len(matches),
    }


def error_metrics(true_arr: np.ndarray, pred_arr: np.ndarray) -> tuple[float, float, float]:
    diff = true_arr - pred_arr
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    peak = float(np.max(np.abs(diff)))
    return mae, rmse, peak


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare True M17 vs Predicted M12 on OpenSim Arm26.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("results/CSV/tinymyo_trial_predictions_audited.csv"),
        help="Path to audited trial-level predictions CSV.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/opensim_mot_audited"),
        help="Directory to write .mot files and comparison plot.",
    )
    args = parser.parse_args()

    true_cls, pred_cls = "M17", "M12"
    case = pick_misclassified_trial(args.csv, true_cls, pred_cls)

    t = np.linspace(0.0, DURATION_S, N_ROWS)

    p_true = MOVEMENT_PROFILES_DEG[true_cls]
    p_pred = MOVEMENT_PROFILES_DEG[pred_cls]

    sh_true = cosine_ramp(t, p_true["r_shoulder_elev"])
    el_true = cosine_ramp(t, p_true["r_elbow_flex"])
    sh_pred = cosine_ramp(t, p_pred["r_shoulder_elev"])
    el_pred = cosine_ramp(t, p_pred["r_elbow_flex"])

    mot_true = args.out_dir / f"arm26_{true_cls}_true_case.mot"
    mot_pred = args.out_dir / f"arm26_{pred_cls}_pred_case.mot"
    write_opensim_mot(mot_true, t, sh_true, el_true, f"arm26_{true_cls}_true")
    write_opensim_mot(mot_pred, t, sh_pred, el_pred, f"arm26_{pred_cls}_pred")

    sh_mae, sh_rmse, sh_peak = error_metrics(sh_true, sh_pred)
    el_mae, el_rmse, el_peak = error_metrics(el_true, el_pred)

    # Plot side-by-side joint comparison
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    fig.suptitle(
        f"OpenSim Arm26 Error-to-Kinematics Case Study: True {true_cls} vs. Predicted {pred_cls}\n"
        f"(Subject: {case['subject']} | Trial: {case['trial']} | Audited Error Mode: 8/30 M17 trials)",
        fontsize=11.5,
        fontweight="bold",
    )

    # Shoulder elevation panel
    ax = axes[0]
    ax.plot(t, sh_true, label=f"True {true_cls} (peak {p_true['r_shoulder_elev']:.1f}°)", color="#1f77b4", lw=2.2)
    ax.plot(t, sh_pred, label=f"Pred {pred_cls} (peak {p_pred['r_shoulder_elev']:.1f}°)", color="#d62728", lw=2.2, ls="--")
    ax.fill_between(t, sh_true, sh_pred, color="#d62728", alpha=0.14, label=f"|Error| (peak {sh_peak:.1f}°)")
    ax.set_title(f"r_shoulder_elev  (MAE: {sh_mae:.2f}° | RMSE: {sh_rmse:.2f}°)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Joint Angle (deg)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")

    # Elbow flexion panel
    ax = axes[1]
    ax.plot(t, el_true, label=f"True {true_cls} (peak {p_true['r_elbow_flex']:.1f}°)", color="#1f77b4", lw=2.2)
    ax.plot(t, el_pred, label=f"Pred {pred_cls} (peak {p_pred['r_elbow_flex']:.1f}°)", color="#d62728", lw=2.2, ls="--")
    ax.fill_between(t, el_true, el_pred, color="#d62728", alpha=0.14, label=f"|Error| (peak {el_peak:.1f}°)")
    ax.set_title(f"r_elbow_flex  (MAE: {el_mae:.2f}° | RMSE: {el_rmse:.2f}°)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Joint Angle (deg)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plot_path = args.out_dir / "M17_vs_M12_true_vs_pred_comparison.png"
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] Saved True .mot : {mot_true}")
    print(f"[OK] Saved Pred .mot : {mot_pred}")
    print(f"[OK] Saved Plot      : {plot_path}")
    print(f"[METRICS] r_shoulder_elev -> MAE={sh_mae:.2f} deg, RMSE={sh_rmse:.2f} deg, PeakErr={sh_peak:.2f} deg")
    print(f"[METRICS] r_elbow_flex    -> MAE={el_mae:.2f} deg, RMSE={el_rmse:.2f} deg, PeakErr={el_peak:.2f} deg")


if __name__ == "__main__":
    main()