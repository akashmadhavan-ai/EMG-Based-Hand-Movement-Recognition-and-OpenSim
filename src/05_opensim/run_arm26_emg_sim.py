from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import opensim as osim

# Paths
PROJECT_ROOT = Path(".")
BOUNDARIES_CSV = PROJECT_ROOT / "results" / "CSV" / "multisubject_trial_boundaries.csv"
NPY_DIR = PROJECT_ROOT / "data" / "processed" / "filtered_npy"
RESULTS_CSV_DIR = PROJECT_ROOT / "results" / "CSV"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
RESULTS_CSV_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Simulation settings
FS = 2000                  # sEMG sampling rate (Hz)
TARGET_SUBJECT = 1         # S1
TARGET_MOVEMENT = None     # None = first trial in CSV; or set e.g. 1..17
FLEXOR_CH = 0              # Channel driving BIClong / BICshort / BRA
EXTENSOR_CH = 1            # Channel driving TRIlong / TRIlat / TRImed
SMOOTH_MS = 100            # Envelope smoothing window (ms)
SIM_DURATION_LIMIT = 3.0   # Cap simulation length (seconds) for fast run


def find_arm26_model() -> Path:
    """Locate arm26.osim in the project or standard OpenSim install paths."""
    candidates = [
        PROJECT_ROOT / "models" / "arm26.osim",
        PROJECT_ROOT / "arm26.osim",
        Path("C:/OpenSim 4.6/Geometry"),  # not the osim file, kept only for ref
        Path("C:/OpenSim 4.6/Models/Arm26/arm26.osim"),
        Path("C:/Users/Public/Documents/OpenSim/4.6/Models/Arm26/arm26.osim"),
        Path(osim.__file__).resolve().parent / "Models" / "Arm26" / "arm26.osim",
    ]
    for p in candidates:
        if p.is_file() and p.suffix == ".osim":
            return p
    # Recursive fallback inside project root
    for p in PROJECT_ROOT.rglob("arm26.osim"):
        return p
    raise FileNotFoundError(
        "Could not find arm26.osim. Copy arm26.osim into D:\\OpenSim_Project\\models\\arm26.osim and re-run."
    )


def compute_emg_envelope(sig_1d: np.ndarray, fs: int = FS, smooth_ms: int = SMOOTH_MS) -> np.ndarray:
    """Rectify, smooth with moving average, and normalize to [0.02, 1.0]."""
    rect = np.abs(sig_1d.astype(np.float64))
    win = max(1, int(fs * smooth_ms / 1000.0))
    kernel = np.ones(win) / win
    env = np.convolve(rect, kernel, mode="same")
    env_min, env_max = env.min(), env.max()
    if env_max - env_min < 1e-8:
        return np.full_like(env, 0.05)
    norm = (env - env_min) / (env_max - env_min)
    return np.clip(norm, 0.02, 1.0)


def load_trial_emg():
    df = pd.read_csv(BOUNDARIES_CSV)
    sub_df = df[df["subject"].astype(str).str.upper().str.replace("S", "").str.strip() == str(TARGET_SUBJECT)]
    if TARGET_MOVEMENT is not None:
        sub_df = sub_df[sub_df["movement"] == TARGET_MOVEMENT]
    if sub_df.empty:
        raise ValueError(f"No matching trial found for S{TARGET_SUBJECT}, movement={TARGET_MOVEMENT}")

    row = sub_df.iloc[0]
    start, end = int(row["start_sample"]), int(row["end_sample"])
    movement = int(row["movement"])
    trial_num = int(row["trial_number"])

    sig = np.load(NPY_DIR / f"S{TARGET_SUBJECT}_E1_filtered.npy")
    max_samples = int(SIM_DURATION_LIMIT * FS)
    end = min(end, sig.shape[0], start + max_samples)
    seg = sig[start:end]

    t = np.arange(seg.shape[0]) / float(FS)
    flex_env = compute_emg_envelope(seg[:, FLEXOR_CH])
    ext_env = compute_emg_envelope(seg[:, EXTENSOR_CH])
    return t, flex_env, ext_env, movement, trial_num


def make_plf(t: np.ndarray, y: np.ndarray, step: int = 20) -> osim.PiecewiseLinearFunction:
    """Downsample trajectory slightly so OpenSim evaluates excitation quickly."""
    plf = osim.PiecewiseLinearFunction()
    for ti, yi in zip(t[::step], y[::step]):
        plf.addPoint(float(ti), float(yi))
    if t[-1] != t[::step][-1]:
        plf.addPoint(float(t[-1]), float(y[-1]))
    return plf


def main():
    model_path = find_arm26_model()
    print(f"Loaded Arm26 model: {model_path}")

    t, flex_env, ext_env, movement, trial_num = load_trial_emg()
    t_end = float(t[-1])
    print(f"Driving S{TARGET_SUBJECT} | Movement M{movement} | Trial {trial_num} | Duration: {t_end:.2f}s")

    model = osim.Model(str(model_path))

    # Attach PrescribedController driven by sEMG envelopes
    controller = osim.PrescribedController()
    controller.setName("emg_prescribed_controller")

    flex_muscles = ["BIClong", "BICshort", "BRA"]
    ext_muscles = ["TRIlong", "TRIlat", "TRImed"]

    muscles = model.getMuscles()
    for name in flex_muscles:
        if muscles.contains(name):
            m = muscles.get(name)
            controller.addActuator(m)
            controller.prescribeControlForActuator(name, make_plf(t, flex_env))

    for name in ext_muscles:
        if muscles.contains(name):
            m = muscles.get(name)
            controller.addActuator(m)
            controller.prescribeControlForActuator(name, make_plf(t, ext_env))

    model.addController(controller)

    # Add simple console/table reporter via State sampling
    state = model.initSystem()
    elbow = model.getCoordinateSet().get("r_elbow_flex")
    elbow.setValue(state, np.deg2rad(15.0))  # Start slightly flexed
    model.equilibrateMuscles(state)

    manager = osim.Manager(model)
    manager.setIntegratorAccuracy(1e-3)
    manager.initialize(state)

    # Step through simulation and log outputs
    dt_log = 0.02  # 50 Hz logging
    log_times = np.arange(0.0, t_end, dt_log)
    rows = []

    for ti in log_times:
        if ti > 0:
            state = manager.integrate(float(ti))
        model.realizeDynamics(state)
        angle_deg = float(np.rad2deg(elbow.getValue(state)))
        vel_deg_s = float(np.rad2deg(elbow.getSpeedValue(state)))
        bic_force = float(muscles.get("BIClong").getFiberForce(state)) if muscles.contains("BIClong") else 0.0
        tri_force = float(muscles.get("TRIlong").getFiberForce(state)) if muscles.contains("TRIlong") else 0.0
        rows.append(
            {
                "time_s": round(float(ti), 3),
                "flex_env": round(float(np.interp(ti, t, flex_env)), 4),
                "ext_env": round(float(np.interp(ti, t, ext_env)), 4),
                "elbow_angle_deg": round(angle_deg, 3),
                "elbow_vel_deg_s": round(vel_deg_s, 3),
                "bic_long_force_N": round(bic_force, 2),
                "tri_long_force_N": round(tri_force, 2),
            }
        )

    out_df = pd.DataFrame(rows)
    out_csv = RESULTS_CSV_DIR / f"arm26_emg_S{TARGET_SUBJECT}_M{movement}_T{trial_num}.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"Saved simulation CSV to {out_csv}")

    # Plot 3-panel biomechanical summary
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)

    axes[0].plot(out_df["time_s"], out_df["flex_env"], label=f"Flexor Env (Ch {FLEXOR_CH})", color="#2b6cb0")
    axes[0].plot(out_df["time_s"], out_df["ext_env"], label=f"Extensor Env (Ch {EXTENSOR_CH})", color="#c53030")
    axes[0].set_ylabel("Norm. Activation")
    axes[0].set_title(f"OpenSim Arm26 EMG-Driven Forward Dynamics — S{TARGET_SUBJECT} M{movement} (Trial {trial_num})")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, linestyle=":", alpha=0.5)

    axes[1].plot(out_df["time_s"], out_df["elbow_angle_deg"], color="#2f855a", linewidth=1.8)
    axes[1].set_ylabel("Elbow Angle (deg)")
    axes[1].grid(True, linestyle=":", alpha=0.5)

    axes[2].plot(out_df["time_s"], out_df["bic_long_force_N"], label="BIClong Force", color="#2b6cb0")
    axes[2].plot(out_df["time_s"], out_df["tri_long_force_N"], label="TRIlong Force", color="#c53030")
    axes[2].set_ylabel("Muscle Force (N)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(loc="upper right")
    axes[2].grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_fig = FIGURES_DIR / f"arm26_emg_S{TARGET_SUBJECT}_M{movement}_T{trial_num}.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved biomechanical plot to {out_fig}")


if __name__ == "__main__":
    main()