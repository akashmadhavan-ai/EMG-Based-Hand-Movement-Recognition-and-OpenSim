from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import opensim as osim

PROJECT_ROOT = Path(".")
REPORT_CSV = PROJECT_ROOT / "results" / "CSV" / "tinymyo_trial_per_class_report.csv"
BOUNDARIES_CSV = PROJECT_ROOT / "results" / "CSV" / "multisubject_trial_boundaries.csv"
NPY_DIR = PROJECT_ROOT / "data" / "processed" / "filtered_npy"
MODEL_PATH = PROJECT_ROOT / "models" / "arm26.osim"
RESULTS_CSV_DIR = PROJECT_ROOT / "results" / "CSV"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

FS = 2000
TARGET_SUBJECT = 1
FLEXOR_CH = 0
EXTENSOR_CH = 1
SMOOTH_MS = 150            # Slightly smoother envelope to reduce step chatter
SIM_DURATION_LIMIT = 3.0
TOP_K = 3


def compute_emg_envelope(sig_1d: np.ndarray) -> np.ndarray:
    rect = np.abs(sig_1d.astype(np.float64))
    win = max(1, int(FS * SMOOTH_MS / 1000.0))
    kernel = np.ones(win) / win
    # Double moving-average pass acts like a smooth triangular low-pass filter
    env = np.convolve(rect, kernel, mode="same")
    env = np.convolve(env, kernel, mode="same")
    env_min, env_max = env.min(), env.max()
    if env_max - env_min < 1e-8:
        return np.full_like(env, 0.05)
    return np.clip((env - env_min) / (env_max - env_min), 0.02, 1.0)


def make_plf(t: np.ndarray, y: np.ndarray, step: int = 20) -> osim.PiecewiseLinearFunction:
    plf = osim.PiecewiseLinearFunction()
    for ti, yi in zip(t[::step], y[::step]):
        plf.addPoint(float(ti), float(yi))
    if t[-1] != t[::step][-1]:
        plf.addPoint(float(t[-1]), float(y[-1]))
    return plf


def add_physiological_elbow_limit(model: osim.Model):
    """Add soft anatomical limits (0 to 145 deg) and light damping to r_elbow_flex."""
    limit_force = osim.CoordinateLimitForce(
        "r_elbow_flex",
        145.0,   # Upper limit (deg)
        10.0,    # Upper stiffness (N*m/deg)
        0.0,     # Lower limit (deg)
        10.0,    # Lower stiffness (N*m/deg)
        1.5,     # Damping (N*m/(deg/s))
        5.0,     # Transition region width (deg)
    )
    limit_force.setName("elbow_physiological_limit")
    model.addForce(limit_force)


def run_single_sim(sig: np.ndarray, start: int, end: int, movement_id: int, trial_num: int):
    end = min(end, sig.shape[0], start + int(SIM_DURATION_LIMIT * FS))
    seg = sig[start:end]
    t = np.arange(seg.shape[0]) / float(FS)
    flex_env = compute_emg_envelope(seg[:, FLEXOR_CH])
    ext_env = compute_emg_envelope(seg[:, EXTENSOR_CH])
    t_end = float(t[-1])

    model = osim.Model(str(MODEL_PATH))

    # Clamp anatomical range of motion + add light passive damping
    elbow_coord = model.getCoordinateSet().get("r_elbow_flex")
    elbow_coord.setRangeMin(np.deg2rad(0.0))
    elbow_coord.setRangeMax(np.deg2rad(145.0))
    add_physiological_elbow_limit(model)

    controller = osim.PrescribedController()
    controller.setName("emg_prescribed_controller")
    muscles = model.getMuscles()

    for name in ["BIClong", "BICshort", "BRA"]:
        if muscles.contains(name):
            controller.addActuator(muscles.get(name))
            controller.prescribeControlForActuator(name, make_plf(t, flex_env))

    for name in ["TRIlong", "TRIlat", "TRImed"]:
        if muscles.contains(name):
            controller.addActuator(muscles.get(name))
            controller.prescribeControlForActuator(name, make_plf(t, ext_env))

    model.addController(controller)
    state = model.initSystem()
    elbow = model.getCoordinateSet().get("r_elbow_flex")
    elbow.setValue(state, np.deg2rad(15.0))
    model.equilibrateMuscles(state)

    # Tighter integrator accuracy eliminates TRIlong solver chatter
    manager = osim.Manager(model)
    manager.setIntegratorAccuracy(1e-5)
    manager.initialize(state)

    log_times = np.arange(0.0, t_end, 0.02)
    rows = []
    for ti in log_times:
        if ti > 0:
            state = manager.integrate(float(ti))
        model.realizeDynamics(state)
        rows.append(
            {
                "movement": f"M{movement_id}",
                "trial_number": trial_num,
                "time_s": round(float(ti), 3),
                "elbow_angle_deg": round(float(np.rad2deg(elbow.getValue(state))), 3),
                "bic_long_force_N": round(float(muscles.get("BIClong").getFiberForce(state)), 2),
                "tri_long_force_N": round(float(muscles.get("TRIlong").getFiberForce(state)), 2),
            }
        )
    return pd.DataFrame(rows)


def main():
    report_df = pd.read_csv(REPORT_CSV).sort_values("f1-score", ascending=False)
    top_classes = report_df.head(TOP_K)
    print("Top movement classes by LOSO Trial-Level F1:")
    print(top_classes[["movement", "precision", "recall", "f1-score"]].to_string(index=False))

    bounds = pd.read_csv(BOUNDARIES_CSV)
    bounds_s = bounds[
        bounds["subject"].astype(str).str.upper().str.replace("S", "").str.strip() == str(TARGET_SUBJECT)
    ]
    sig = np.load(NPY_DIR / f"S{TARGET_SUBJECT}_E1_filtered.npy")

    all_dfs = []
    for _, row_top in top_classes.iterrows():
        m_id = int(str(row_top["movement"]).upper().replace("M", "").strip())
        f1_pct = float(row_top["f1-score"]) * 100
        sub = bounds_s[bounds_s["movement"] == m_id]
        if sub.empty:
            print(f"Skipping M{m_id}: no trial found for S{TARGET_SUBJECT}")
            continue
        tr = sub.iloc[0]
        print(f"Simulating S{TARGET_SUBJECT} M{m_id} (F1={f1_pct:.1f}%) Trial {int(tr['trial_number'])}...")
        sim_df = run_single_sim(sig, int(tr["start_sample"]), int(tr["end_sample"]), m_id, int(tr["trial_number"]))
        sim_df["label"] = f"M{m_id} (F1: {f1_pct:.1f}%)"
        all_dfs.append(sim_df)

    combined = pd.concat(all_dfs, ignore_index=True)
    out_csv = RESULTS_CSV_DIR / "arm26_top3_movements_sim.csv"
    combined.to_csv(out_csv, index=False)
    print(f"\nSaved combined CSV to {out_csv}")

    fig, axes = plt.subplots(3, 1, figsize=(9.5, 8.5), sharex=True)
    colors = ["#2b6cb0", "#2f855a", "#c53030"]

    for (label, grp), color in zip(combined.groupby("label", sort=False), colors):
        axes[0].plot(grp["time_s"], grp["elbow_angle_deg"], label=label, color=color, linewidth=1.8)
        axes[1].plot(grp["time_s"], grp["bic_long_force_N"], label=label, color=color, linewidth=1.6)
        axes[2].plot(grp["time_s"], grp["tri_long_force_N"], label=label, color=color, linewidth=1.6)

    axes[0].set_ylabel("Elbow Angle (deg)")
    axes[0].set_ylim(-5, 155)
    axes[0].set_title(f"OpenSim Arm26 Comparison (0–145° Limit, Damped) — Top {TOP_K} Movements (S{TARGET_SUBJECT})")
    axes[0].legend(loc="best")
    axes[0].grid(True, linestyle=":", alpha=0.5)

    axes[1].set_ylabel("BIClong Force (N)")
    axes[1].grid(True, linestyle=":", alpha=0.5)

    axes[2].set_ylabel("TRIlong Force (N)")
    axes[2].set_xlabel("Time (s)")
    axes[2].grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_fig = FIGURES_DIR / "arm26_top3_comparison.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved multi-movement plot to {out_fig}")


if __name__ == "__main__":
    main()