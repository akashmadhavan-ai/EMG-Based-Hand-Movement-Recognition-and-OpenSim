from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import numpy as np


def load_pose_table(map_script: Path, coords: list[str], n_classes: int) -> np.ndarray:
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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(header + body) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Export ground-truth .sto for any trial_id from eval_logits .npz")
    p.add_argument("--logits", type=Path, default=Path("results/eval_logits/S1_eval_logits.npz"))
    p.add_argument("--map-script", type=Path, default=Path("src/05_opensim/map_emg_to_wrist_hand_sto.py"))
    p.add_argument("--trial-id", type=int, required=True)
    p.add_argument("--dt", type=float, default=0.05, help="Frame step in seconds (used if time array is absent)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    d = np.load(args.logits, allow_pickle=True)
    tids = d["trial_id"]
    mask = tids == args.trial_id
    if not np.any(mask):
        raise ValueError(f"trial_id={args.trial_id} not found. Available: {np.unique(tids)[:15]}")

    label_key = next((k for k in ["y_true", "labels", "label", "y", "target"] if k in d.keys()), None)
    if label_key is None:
        raise KeyError(f"No ground-truth label key found. Available keys: {list(d.keys())}")

    y_true = d[label_key][mask].astype(int)
    n_classes = int(d["logits"].shape[1])

    # Match exact wrist.osim coordinate order from S1_trial_1_ground_truth.sto
    coords = ["flexion", "deviation", "pro_sup", "thumb_abd", "thumb_flex", "MCP2_flex", "PIP_flex", "DIP_flex"]
    pose_mat = load_pose_table(args.map_script, coords, n_classes)

    angles = pose_mat[y_true]
    if "thumb_abd" in coords:
        idx = coords.index("thumb_abd")
        angles[:, idx] = np.clip(angles[:, idx], -45.0, 15.0)

    t = np.arange(len(y_true), dtype=np.float64) * args.dt
    write_sto(args.out, t, coords, angles)
    print(f"[OK] Saved GT ({len(y_true)} frames, classes={np.unique(y_true)}) -> {args.out}")


if __name__ == "__main__":
    main()