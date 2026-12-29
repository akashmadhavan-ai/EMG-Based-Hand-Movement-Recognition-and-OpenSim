"""Map 17-class NinaPro DB2 E1 EMG activations to OpenSim wrist/finger .sto motion.

This template replaces the Arm26 elbow-only smoke test (Item 16) with an
upper-extremity wrist + finger DOF interface driven by EMG probabilities
(0 = Rest, 1..17 = Exercise 1 movements).

Adjust `COORDINATES` and `MOVEMENT_TO_SYNERGY` to match the exact coordinate
names and joint limits in your chosen upper-extremity .osim model.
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

# ---------------------------------------------------------------------------
# Upper-extremity wrist & finger coordinates (degrees)
# ---------------------------------------------------------------------------
COORDINATES = [
    "wrist_flexion",     # + flexion, - extension
    "wrist_deviation",   # + ulnar, - radial
    "thumb_flexion",     # 0 neutral, + flexion
    "index_flexion",     # 0 extended, + flexed
    "middle_flexion",    # 0 extended, + flexed
    "ring_flexion",      # 0 extended, + flexed
    "pinky_flexion",     # 0 extended, + flexed
]

# Approximate target posture (degrees) per class: 0 = Rest, 1..17 = E1 movements
# NinaPro DB2 E1 covers basic finger & wrist movements (flexion/extension, grasps, etc.)
MOVEMENT_TO_POSTURE_DEG: dict[int, list[float]] = {
    0:  [0.0,   0.0,  0.0,   0.0,   0.0,   0.0,   0.0],   # Rest
    1:  [0.0,   0.0,  35.0,  0.0,   0.0,   0.0,   0.0],   # Thumb up / extension-flexion
    2:  [0.0,   0.0,  0.0,   50.0,  0.0,   0.0,   0.0],   # Index flexion
    3:  [0.0,   0.0,  0.0,   -10.0, 0.0,   0.0,   0.0],   # Index extension
    4:  [0.0,   0.0,  0.0,   0.0,   50.0,  0.0,   0.0],   # Middle flexion
    5:  [0.0,   0.0,  0.0,   0.0,   -10.0, 0.0,   0.0],   # Middle extension
    6:  [0.0,   0.0,  0.0,   0.0,   0.0,   50.0,  50.0],  # Ring/little flexion
    7:  [0.0,   0.0,  0.0,   0.0,   0.0,   -10.0, -10.0], # Ring/little extension
    8:  [0.0,   0.0,  40.0,  45.0,  0.0,   0.0,   0.0],   # Thumb-index opposition / pinch
    9:  [0.0,   0.0,  40.0,  0.0,   45.0,  0.0,   0.0],   # Thumb-middle opposition
    10: [0.0,   0.0,  40.0,  0.0,   0.0,   45.0,  0.0],   # Thumb-ring opposition
    11: [0.0,   0.0,  40.0,  0.0,   0.0,   0.0,   45.0],  # Thumb-pinky opposition
    12: [0.0,   0.0,  45.0,  65.0,  65.0,  65.0,  65.0],  # Fist / full finger flexion
    13: [35.0,  0.0,  10.0,  15.0,  15.0,  15.0,  15.0],  # Wrist flexion
    14: [-35.0, 0.0,  5.0,   5.0,   5.0,   5.0,   5.0],   # Wrist extension
    15: [0.0,   20.0, 5.0,   5.0,   5.0,   5.0,   5.0],   # Wrist ulnar deviation
    16: [0.0,  -20.0, 5.0,   5.0,   5.0,   5.0,   5.0],   # Wrist radial deviation
    17: [0.0,   0.0,  -15.0, -10.0, -10.0, -10.0, -10.0], # Hand open / full extension
}


def build_posture_matrix() -> np.ndarray:
    """Return matrix of shape (18, n_coords) mapping class probs to joint degrees."""
    n_classes = config.N_CLASSES + 1  # 0 (Rest) + 1..17 (Movements)
    return np.array([MOVEMENT_TO_POSTURE_DEG[c] for c in range(n_classes)], dtype=np.float64)


def smooth_trajectories(angles: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    """Causal exponential moving average for smooth biomechanical transitions."""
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
    """Write a standard tab-delimited OpenSim .sto motion file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = len(times)
    n_cols = len(coordinates) + 1  # time + coordinates

    lines = [
        out_path.stem,
        "version=1",
        f"nRows={n_rows}",
        f"nColumns={n_cols}",
        f"inDegrees={'yes' if in_degrees else 'no'}",
        "endheader",
        "\t".join(["time"] + coordinates),
    ]
    for t, row in zip(times, angles):
        vals = [f"{t:.6f}"] + [f"{v:.4f}" for v in row]
        lines.append("\t".join(vals))

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def probs_to_sto(
    probs: np.ndarray,
    out_path: Path,
    dt: float | None = None,
    smooth_alpha: float = 0.25,
) -> Path:
    """Convert (N_windows, 18) class probabilities into an OpenSim .sto file."""
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != config.N_CLASSES + 1:
        raise ValueError(f"Expected probs shape (N, {config.N_CLASSES + 1}), got {probs.shape}")

    if dt is None:
        dt = config.STRIDE / config.FS  # 100 / 2000 = 0.05 s (50 ms)

    posture_matrix = build_posture_matrix()
    raw_angles = probs @ posture_matrix
    smooth_angles = smooth_trajectories(raw_angles, alpha=smooth_alpha)
    times = np.arange(len(probs), dtype=np.float64) * dt

    write_opensim_sto(out_path, times, smooth_angles, COORDINATES, in_degrees=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Map 17-class NinaPro DB2 E1 probs to OpenSim .sto")
    parser.add_argument(
        "--out-sto",
        type=Path,
        default=config.RESULTS_DIR / "opensim" / "emg_wrist_hand_demo.sto",
        help="Output OpenSim .sto motion file path",
    )
    parser.add_argument("--alpha", type=float, default=0.25, help="EMA smoothing factor (0..1)")
    args = parser.parse_args()

    # Smoke-test demo trajectory: Rest -> Fist (12) -> Wrist Flex (13) -> Wrist Ext (14) -> Rest
    n_steps = 100
    probs = np.zeros((n_steps, config.N_CLASSES + 1), dtype=np.float64)
    probs[0:20, 0] = 1.0    # Rest
    probs[20:45, 12] = 1.0  # Fist
    probs[45:65, 13] = 1.0  # Wrist flexion
    probs[65:85, 14] = 1.0  # Wrist extension
    probs[85:100, 0] = 1.0  # Rest

    out = probs_to_sto(probs, args.out_sto, smooth_alpha=args.alpha)
    print(f"[OK] Wrote OpenSim .sto ({n_steps} frames, dt={config.STRIDE / config.FS:.3f}s) -> {out}")


if __name__ == "__main__":
    main()
