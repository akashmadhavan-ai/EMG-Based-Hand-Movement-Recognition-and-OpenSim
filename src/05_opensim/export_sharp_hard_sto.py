from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd


def softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / max(temp, 1e-6)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def read_sto(sto_path: Path) -> tuple[list[str], pd.DataFrame]:
    lines = sto_path.read_text(encoding="utf-8").splitlines()
    end_idx = next(i for i, l in enumerate(lines) if l.strip().lower() == "endheader")
    df = pd.read_csv(sto_path, sep=r"\s+", skiprows=end_idx + 1, engine="python")
    return lines[: end_idx + 1], df


def write_sto(out_path: Path, t: np.ndarray, coords: list[str], angles: np.ndarray) -> None:
    header = [
        out_path.stem,
        "version=1",
        f"nRows={len(t)}",
        f"nColumns={len(coords) + 1}",
        "inDegrees=yes",
        "endheader",
    ]
    body = ["\t".join(["time"] + coords)]
    for i in range(len(t)):
        row = [f"{t[i]:.4f}"] + [f"{angles[i, j]:.4f}" for j in range(len(coords))]
        body.append("\t".join(row))
    out_path.write_text("\n".join(header + body) + "\n", encoding="utf-8")


def load_pose_table(map_script: Path, coords: list[str], n_classes: int) -> np.ndarray:
    """Load MOVEMENT_TO_POSTURE_DEG (dict[int, list[float]]) from map_emg_to_wrist_hand_sto.py."""
    if not map_script.exists():
        raise FileNotFoundError(f"Mapping script not found: {map_script}")

    spec = importlib.util.spec_from_file_location("map_emg_mod", map_script)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    g_map = getattr(mod, "MOVEMENT_TO_POSTURE_DEG", None)
    if not isinstance(g_map, dict):
        raise RuntimeError("Could not find MOVEMENT_TO_POSTURE_DEG in map_emg_to_wrist_hand_sto.py.")

    pose_mat = np.zeros((n_classes, len(coords)), dtype=np.float64)
    for cls_idx, vals in g_map.items():
        if isinstance(cls_idx, (int, np.integer)) and 0 <= int(cls_idx) < n_classes:
            pose_mat[int(cls_idx), : len(vals)] = np.asarray(vals[: len(coords)], dtype=np.float64)
    return pose_mat


def main() -> None:
    p = argparse.ArgumentParser(description="Export temperature-scaled and hard (top-1) .sto trajectories for S1_trial_1.")
    p.add_argument("--logits", type=Path, default=Path("results/eval_logits/S1_eval_logits.npz"))
    p.add_argument("--gt-sto", type=Path, default=Path("results/opensim/S1_trial_1_ground_truth.sto"))
    p.add_argument("--map-script", type=Path, default=Path("src/05_opensim/map_emg_to_wrist_hand_sto.py"))
    p.add_argument("--temp", type=float, default=0.35)
    p.add_argument("--trial-id", type=int, default=1)
    p.add_argument("--out-dir", type=Path, default=Path("results/opensim"))
    p.add_argument("--out", type=Path, default=None, help="Explicit output path for temperature-scaled .sto")
    p.add_argument("--hard-out", type=Path, default=None, help="Explicit output path for hard (top-1) .sto")
    args = p.parse_args()

    data = np.load(args.logits, allow_pickle=True)
    logits = data["logits"].astype(np.float64)
    trial_ids = data["trial_id"]

    mask = trial_ids == args.trial_id
    if not np.any(mask):
        unique_ids = np.unique(trial_ids)[:10]
        raise ValueError(f"trial_id={args.trial_id} not found. Sample IDs: {unique_ids}")

    logits_t = logits[mask]
    _, gt_df = read_sto(args.gt_sto)
    coords = [c for c in gt_df.columns if c != "time"]

    n = min(len(logits_t), len(gt_df))
    logits_t = logits_t[:n]
    t = gt_df["time"].to_numpy(dtype=np.float64)[:n]

    pose_mat = load_pose_table(args.map_script, coords, logits_t.shape[1])

    # Temperature-scaled and Hard (top-1)
    p_sharp = softmax(logits_t, temp=args.temp)
    p_hard = np.zeros_like(logits_t)
    p_hard[np.arange(len(logits_t)), np.argmax(logits_t, axis=1)] = 1.0

    ang_sharp = p_sharp @ pose_mat
    ang_hard = p_hard @ pose_mat

    # Enforce wrist.osim ROM clamp on thumb_abd [-45.0, 15.0] deg
    if "thumb_abd" in coords:
        idx = coords.index("thumb_abd")
        ang_sharp[:, idx] = np.clip(ang_sharp[:, idx], -45.0, 15.0)
        ang_hard[:, idx] = np.clip(ang_hard[:, idx], -45.0, 15.0)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_sharp = args.out if args.out is not None else args.out_dir / "S1_trial_1_sharp.sto"
    out_hard = args.hard_out if args.hard_out is not None else args.out_dir / "S1_trial_1_hard.sto"
    out_sharp.parent.mkdir(parents=True, exist_ok=True)
    out_hard.parent.mkdir(parents=True, exist_ok=True)

    write_sto(out_sharp, t, coords, ang_sharp)
    write_sto(out_hard, t, coords, ang_hard)

    # Print RMSE summary side-by-side
    gt_vals = gt_df[coords].to_numpy(dtype=np.float64)[:n]
    rmse_sharp = np.sqrt(np.mean((gt_vals - ang_sharp) ** 2, axis=0))
    rmse_hard = np.sqrt(np.mean((gt_vals - ang_hard) ** 2, axis=0))

    print(f"\n=== S1_trial_1 RMSE Comparison ({n} frames) ===")
    print(f"{'Joint':<14} | {'Scaled (T=' + str(args.temp) + ')':>15} | {'Hard (top-1)':>12}")
    print("-" * 48)
    for c, rs, rh in zip(coords, rmse_sharp, rmse_hard):
        print(f"{c:<14} | {rs:>14.2f}° | {rh:>11.2f}°")
    print("-" * 48)
    print(f"{'MEAN RMSE':<14} | {rmse_sharp.mean():>14.2f}° | {rmse_hard.mean():>11.2f}°\n")
    print(f"[OK] Saved -> {out_sharp}")
    print(f"[OK] Saved -> {out_hard}")


if __name__ == "__main__":
    main()