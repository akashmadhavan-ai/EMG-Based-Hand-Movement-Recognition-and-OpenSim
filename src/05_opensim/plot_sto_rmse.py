from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def read_sto(sto_path: Path) -> tuple[dict[str, str], pd.DataFrame]:
    """Read an OpenSim .sto file into a header dict and a pandas DataFrame."""
    header: dict[str, str] = {}
    end_idx = None

    lines = sto_path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.lower() == "endheader":
            end_idx = i
            break
        if "=" in stripped:
            k, v = stripped.split("=", 1)
            header[k.strip()] = v.strip()

    if end_idx is None:
        raise ValueError(f"Missing 'endheader' in {sto_path}")

    df = pd.read_csv(sto_path, sep=r"\s+", skiprows=end_idx + 1, engine="python")
    return header, df


def main() -> None:
    p = argparse.ArgumentParser(description="Plot ground-truth vs. predicted .sto joint angles and per-joint RMSE.")
    p.add_argument("--gt", type=Path, default=Path("results/opensim/S1_trial_1_ground_truth.sto"))
    p.add_argument("--pred", type=Path, default=Path("results/opensim/S1_trial_1_predicted.sto"))
    p.add_argument("--out", type=Path, default=Path("results/opensim/S1_trial_1_rmse_comparison.png"))
    p.add_argument("--show", action="store_true", help="Display interactive Matplotlib window")
    args = p.parse_args()

    if not args.gt.exists():
        raise FileNotFoundError(f"Ground-truth .sto not found: {args.gt}")
    if not args.pred.exists():
        raise FileNotFoundError(f"Predicted .sto not found: {args.pred}")

    _, gt_df = read_sto(args.gt)
    _, pred_df = read_sto(args.pred)

    # Align on shared coordinates and length
    coords = [c for c in gt_df.columns if c != "time" and c in pred_df.columns]
    if not coords:
        raise ValueError("No matching coordinate columns found between the two .sto files.")

    n = min(len(gt_df), len(pred_df))
    t = gt_df["time"].to_numpy(dtype=np.float64)[:n]

    # Compute per-joint RMSE
    rmse_map: dict[str, float] = {}
    for c in coords:
        y_gt = gt_df[c].to_numpy(dtype=np.float64)[:n]
        y_pr = pred_df[c].to_numpy(dtype=np.float64)[:n]
        rmse_map[c] = float(np.sqrt(np.mean((y_gt - y_pr) ** 2)))

    mean_rmse = float(np.mean(list(rmse_map.values())))
    print(f"\n=== Per-Joint RMSE: {args.gt.name} vs {args.pred.name} ({n} frames) ===")
    for c, val in sorted(rmse_map.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {c:<16}: {val:6.2f} deg")
    print(f"  {'MEAN RMSE':<16}: {mean_rmse:6.2f} deg\n")

    # Build figure: grid of joint trajectories + RMSE bar chart
    n_cols = 2
    n_rows_traj = int(np.ceil(len(coords) / n_cols))
    fig = plt.figure(figsize=(13, 2.6 * n_rows_traj + 3.2))
    gs = fig.add_gridspec(n_rows_traj + 1, n_cols, hspace=0.48, wspace=0.24)

    for idx, c in enumerate(coords):
        r, col = divmod(idx, n_cols)
        ax = fig.add_subplot(gs[r, col])
        y_gt = gt_df[c].to_numpy(dtype=np.float64)[:n]
        y_pr = pred_df[c].to_numpy(dtype=np.float64)[:n]

        ax.plot(t, y_gt, label="Ground Truth", linewidth=1.8, color="#1f77b4")
        ax.plot(t, y_pr, label="Predicted", linewidth=1.5, linestyle="--", color="#d62728")
        ax.set_title(f"{c}  (RMSE = {rmse_map[c]:.2f}°)", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Time (s)", fontsize=9)
        ax.set_ylabel("Angle (deg)", fontsize=9)
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8, loc="best")

    # Bottom row: per-joint RMSE bar chart spanning both columns
    ax_bar = fig.add_subplot(gs[n_rows_traj, :])
    sorted_items = sorted(rmse_map.items(), key=lambda kv: kv[1], reverse=True)
    names = [k for k, _ in sorted_items]
    vals = [v for _, v in sorted_items]

    bars = ax_bar.bar(names, vals, color="#2b6cb0", alpha=0.88, edgecolor="white")
    ax_bar.axhline(mean_rmse, color="#d62728", linestyle="--", linewidth=1.3, label=f"Mean RMSE = {mean_rmse:.2f}°")
    ax_bar.set_title("Per-Joint RMSE (degrees)", fontsize=11, fontweight="bold")
    ax_bar.set_ylabel("RMSE (deg)", fontsize=9.5)
    ax_bar.grid(axis="y", alpha=0.3)
    ax_bar.legend(fontsize=9)
    plt.setp(ax_bar.get_xticklabels(), rotation=20, ha="right", fontsize=9)

    for bar, v in zip(bars, vals):
        ax_bar.text(bar.get_x() + bar.get_width() / 2, v + 0.15, f"{v:.2f}°", ha="center", va="bottom", fontsize=8)

    fig.suptitle(f"Wrist Kinematics Comparison — {args.gt.stem} vs {args.pred.stem}", fontsize=13, fontweight="bold", y=0.995)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=180, bbox_inches="tight")
    print(f"[OK] Saved plot -> {args.out}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
