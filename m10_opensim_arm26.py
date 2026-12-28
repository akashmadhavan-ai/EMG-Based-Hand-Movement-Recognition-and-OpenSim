from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

# --- Paths ---
OUT_DIR = Path("results") / "m10_opensim"
OUT_DIR.mkdir(parents=True, exist_ok=True)
STO_PATH = OUT_DIR / "arm26_controls.sto"
MOT_PATH = OUT_DIR / "arm26_elbow_motion.mot"
PNG_PATH = OUT_DIR / "m10_arm26_preview.png"

# --- Signal & Simulation Config ---
FS = 2000          # NinaPro DB2 sampling rate (Hz)
DURATION_S = 6.0   # 6-second demo sequence: Rest -> Flexion -> Hold -> Extension
T = np.arange(0, DURATION_S, 1.0 / FS)

# 6 muscles in OpenSim 4.6 arm26 model
MUSCLES = ["BIClong", "BICshort", "BRA", "TRIlong", "TRIlat", "TRImed"]

# Low-pass envelope filter (4th-order Butterworth @ 6 Hz, matching EMG biomechanics standards)
SOS_ENV = butter(4, 6.0, btype="lowpass", fs=FS, output="sos")


def build_gesture_activation_demo():
    """
    Simulate a calibrated gesture sequence mapped from 1D-CNN predictions
    (88.64% Macro-F1, 2-trial calib) to agonist/antagonist muscle drives:
      0.0-1.0s : Rest
      1.0-3.0s : Elbow Flexion (Biceps/Brachialis active)
      3.0-4.0s : Isometric Hold
      4.0-6.0s : Elbow Extension (Triceps active)
    """
    rng = np.random.default_rng(42)

    flex_cmd = np.zeros_like(T)
    ext_cmd = np.zeros_like(T)

    flex_cmd[(T >= 1.0) & (T < 3.0)] = 0.85
    flex_cmd[(T >= 3.0) & (T < 4.0)] = 0.45
    ext_cmd[(T >= 4.0) & (T < 5.6)] = 0.75

    # Generate synthetic rectified sEMG bursts + low-pass envelope
    raw_flex = flex_cmd * (0.6 + 0.4 * np.abs(rng.normal(0, 1, len(T)))) + 0.03 * np.abs(rng.normal(0, 1, len(T)))
    raw_ext = ext_cmd * (0.6 + 0.4 * np.abs(rng.normal(0, 1, len(T)))) + 0.03 * np.abs(rng.normal(0, 1, len(T)))

    env_flex = np.clip(sosfiltfilt(SOS_ENV, raw_flex), 0.02, 1.0)
    env_ext = np.clip(sosfiltfilt(SOS_ENV, raw_ext), 0.02, 1.0)

    # Distribute to the 6 arm26 muscles
    controls = pd.DataFrame({
        "time": T,
        "TRIlong": np.clip(0.95 * env_ext, 0.02, 1.0),
        "TRIlat":  np.clip(0.85 * env_ext, 0.02, 1.0),
        "TRImed":  np.clip(0.80 * env_ext, 0.02, 1.0),
        "BIClong": np.clip(0.95 * env_flex, 0.02, 1.0),
        "BICshort": np.clip(0.85 * env_flex, 0.02, 1.0),
        "BRA":     np.clip(1.00 * env_flex, 0.02, 1.0),
    })

    # Downsample to 100 Hz for clean OpenSim .sto / .mot files
    return controls.iloc[::20].reset_index(drop=True)


def write_sto(df: pd.DataFrame, path: Path, name: str, in_degrees: str = "no"):
    """Write an OpenSim 4.6 compatible .sto / .mot Storage file."""
    n_rows, n_cols = df.shape
    header = [
        name,
        "version=1",
        f"nRows={n_rows}",
        f"nColumns={n_cols}",
        f"inDegrees={in_degrees}",
        "endheader",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(header) + "\n")
        f.write("\t".join(df.columns) + "\n")
        for row in df.itertuples(index=False, name=None):
            f.write("\t".join(f"{val:.6f}" for val in row) + "\n")


def main():
    ctrl_df = build_gesture_activation_demo()
    write_sto(ctrl_df, STO_PATH, name="arm26_sEMG_controls", in_degrees="no")
    print(f"Saved OpenSim controls -> {STO_PATH}")

    # Simple kinematic elbow angle preview (degrees) driven by flexor - extensor difference
    net_drive = (ctrl_df["BRA"] - ctrl_df["TRIlong"]).to_numpy()
    dt = ctrl_df["time"].diff().fillna(0.01).to_numpy()
    angle = np.zeros_like(net_drive)
    for i in range(1, len(angle)):
        vel = 85.0 * net_drive[i]
        angle[i] = np.clip(angle[i - 1] + vel * dt[i], 0.0, 125.0)

    mot_df = pd.DataFrame({
        "time": ctrl_df["time"],
        "r_shoulder_elev": np.zeros_like(angle),
        "r_elbow_flex": angle,
    })
    write_sto(mot_df, MOT_PATH, name="arm26_sEMG_motion", in_degrees="yes")
    print(f"Saved OpenSim motion   -> {MOT_PATH}")

    # Optional: Run plot preview
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), dpi=200, sharex=True)
    fig.suptitle("M10: sEMG-Driven OpenSim 4.6 arm26 Control & Elbow Flexion Preview", fontsize=12, fontweight="bold")

    ax1.plot(ctrl_df["time"], ctrl_df["BRA"], label="BRA / BIC (Flexors)", color="#2563EB", linewidth=2)
    ax1.plot(ctrl_df["time"], ctrl_df["TRIlong"], label="TRIlong / lat / med (Extensors)", color="#EF4444", linewidth=2)
    ax1.set_ylabel("Muscle Activation (0–1)")
    ax1.set_ylim(0, 1.05)
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.25, linestyle="--")

    ax2.plot(mot_df["time"], mot_df["r_elbow_flex"], label="r_elbow_flex (deg)", color="#059669", linewidth=2.2)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Elbow Flexion (°)")
    ax2.set_ylim(-5, 135)
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.25, linestyle="--")

    plt.tight_layout()
    plt.savefig(PNG_PATH, dpi=200, bbox_inches="tight")
    print(f"Saved preview plot     -> {PNG_PATH}")
    plt.show()


if __name__ == "__main__":
    main()
