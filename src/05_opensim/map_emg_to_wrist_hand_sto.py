r"""Map 17-class NinaPro DB2 E1 EMG activations to OpenSim wrist.osim .sto motion.

Uses exact coordinate names from:
  C:\OpenSim 4.6-2026-04-11-a0637fa\Resources\Models\WristModel\wrist.osim
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import config

# Exact coordinate names from wrist.osim
COORDINATES = [
    "flexion",       # wrist flexion (+) / extension (-)
    "deviation",     # wrist ulnar (+) / radial (-) deviation
    "pro_sup",       # forearm pronation / supination
    "thumb_abd",     # thumb abduction
    "thumb_flex",    # thumb flexion
    "MCP2_flex",     # index/finger MCP flexion
    "PIP_flex",      # PIP flexion
    "DIP_flex",      # DIP flexion
]

# Approximate target posture (degrees) per class: 0 = Rest, 1..17 = E1 movements
MOVEMENT_TO_POSTURE_DEG: dict[int, list[float]] = {
    #     flex   dev    pro    t_abd  t_flx  MCP2   PIP    DIP
    0:  [  0.0,   0.0,   0.0,   0.0,   0.0,   0.0,   0.0,   0.0],   # Rest
    1:  [  0.0,   0.0,   0.0,  25.0,  30.0,   0.0,   0.0,   0.0],   # Thumb up / flexion
    2:  [  0.0,   0.0,   0.0,   0.0,   0.0,  55.0,  45.0,  30.0],   # Index flexion
    3:  [  0.0,   0.0,   0.0,   0.0,   0.0, -10.0,   0.0,   0.0],   # Index extension
    4:  [  0.0,   0.0,   0.0,   0.0,   0.0,  35.0,  30.0,  20.0],   # Middle flexion (coupled proxy)
    5:  [  0.0,   0.0,   0.0,   0.0,   0.0,  -5.0,   0.0,   0.0],   # Middle extension
    6:  [  0.0,   0.0,   0.0,   0.0,   0.0,  45.0,  40.0,  25.0],   # Ring/little flexion
    7:  [  0.0,   0.0,   0.0,   0.0,   0.0,  -5.0,   0.0,   0.0],   # Ring/little extension
    8:  [  0.0,   0.0,   0.0,  20.0,  40.0,  50.0,  40.0,  25.0],   # Thumb-index pinch
    9:  [  0.0,   0.0,   0.0,  20.0,  40.0,  30.0,  25.0,  15.0],   # Thumb-middle opposition
    10: [  0.0,   0.0,   0.0,  15.0,  35.0,  25.0,  20.0,  10.0],   # Thumb-ring opposition
    11: [  0.0,   0.0,   0.0,  15.0,  35.0,  20.0,  15.0,  10.0],   # Thumb-pinky opposition
    12: [  5.0,   0.0,   0.0,  20.0,  45.0,  75.0,  80.0,  55.0],   # Fist / full finger flexion
    13: [ 45.0,   0.0,   0.0,   0.0,  10.0,  15.0,  15.0,  10.0],   # Wrist flexion
    14: [-45.0,   0.0,   0.0,   0.0,   5.0,   5.0,   5.0,   5.0],   # Wrist extension
    15: [  0.0,  25.0,   0.0,   0.0,   5.0,   5.0,   5.0,   5.0],   # Wrist ulnar deviation
    16: [  0.0, -25.0,   0.0,   0.0,   5.0,   5.0,   5.0,   5.0],   # Wrist radial deviation
    17: [  0.0,   0.0,   0.0, -15.0, -10.0, -15.0,   0.0,   0.0],   # Hand open / full extension
}


def build_posture_matrix() -> np.ndarray:
    n_classes = config.N_CLASSES + 1  # 0 (Rest) + 1..17 (Movements)
    return np.array([MOVEMENT_TO_POSTURE_DEG[c] for c in range(n_classes)], dtype=np.float64)


def smooth_trajectories(angles: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    smoothed = np.zeros_like(angles, dtype=np.float64)
    smoothed[0] = angles[0]
    for t in range(1, len(angles)):
        smoothed[t] = alpha * angles[t] + (1.0 - alpha) * smoothed[t - 1]
    return smoothed


def write_opensim_sto(
    out_path: Path,
    times: np.ndarray,
    angles: np.ndarray,
    coordinates: list[str] = COORDINATES,
    in_degrees: bool = True,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        out_path.stem,
        "version=1",
        f"nRows={len(times)}",
        f"nColumns={len(coordinates) + 1}",
        f"inDegrees={'yes' if in_degrees else 'no'}",
        "endheader",
        "\t".join(["time"] + coordinates),
    ]
    for t, row in zip(times, angles):
        lines.append("\t".join([f"{t:.6f}"] + [f"{v:.4f}" for v in row]))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def probs_to_sto(
    probs: np.ndarray,
    out_path: Path,
    dt: float | None = None,
    smooth_alpha: float = 0.25,
) -> Path:
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != config.N_CLASSES + 1:
        raise ValueError(f"Expected probs shape (N, {config.N_CLASSES + 1}), got {probs.shape}")
    if dt is None:
        dt = config.STRIDE / config.FS  # 0.05 s (50 ms)

    raw_angles = probs @ build_posture_matrix()
    smooth_angles = smooth_trajectories(raw_angles, alpha=smooth_alpha)
    times = np.arange(len(probs), dtype=np.float64) * dt
    write_opensim_sto(out_path, times, smooth_angles, COORDINATES, in_degrees=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Map 17-class NinaPro DB2 E1 probs to wrist.osim .sto")
    parser.add_argument(
        "--out-sto",
        type=Path,
        default=config.RESULTS_DIR / "opensim" / "emg_wrist_hand_demo.sto",
    )
    parser.add_argument("--alpha", type=float, default=0.25)
    args = parser.parse_args()

    # Demo trajectory: Rest -> Fist (12) -> Wrist Flex (13) -> Wrist Ext (14) -> Pinch (8) -> Rest
    n_steps = 120
    probs = np.zeros((n_steps, config.N_CLASSES + 1), dtype=np.float64)
    probs[0:20, 0] = 1.0    # Rest
    probs[20:45, 12] = 1.0  # Fist
    probs[45:65, 13] = 1.0  # Wrist flexion
    probs[65:85, 14] = 1.0  # Wrist extension
    probs[85:105, 8] = 1.0  # Thumb-index pinch
    probs[105:120, 0] = 1.0 # Rest

    out = probs_to_sto(probs, args.out_sto, smooth_alpha=args.alpha)
    print(f"[OK] Wrote wrist.osim .sto ({n_steps} frames, {len(COORDINATES)} DOFs) -> {out}")


if __name__ == "__main__":
    main()

