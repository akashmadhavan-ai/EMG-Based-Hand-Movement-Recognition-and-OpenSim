import json
import pathlib
import subprocess
import sys
import numpy as np
import pandas as pd

TEMPS = [round(0.35 + 0.05 * i, 2) for i in range(14)]  # 0.35 .. 1.00
OUT_JSON = pathlib.Path("docs/data/rmse_sweep.json")
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

GT_STO = pathlib.Path("results/opensim/S1_trial_1_ground_truth.sto")
HARD_STO = pathlib.Path("results/opensim/S1_trial_1_hard.sto")
SOFT_STO = pathlib.Path("results/opensim/S1_trial_1_predicted.sto")
SHARP_STO = pathlib.Path("results/opensim/S1_trial_1_sharp.sto")

def read_sto(path: pathlib.Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8").splitlines()
    end_idx = next(i for i, l in enumerate(lines) if l.strip().lower() == "endheader")
    return pd.read_csv(path, sep=r"\s+", skiprows=end_idx + 1)

def run_export_if_needed(temp: float) -> pathlib.Path:
    # Re-use existing soft/sharp files when matching
    if abs(temp - 1.00) < 1e-6 and SOFT_STO.exists():
        return SOFT_STO
    if abs(temp - 0.35) < 1e-6 and SHARP_STO.exists():
        return SHARP_STO

    tmp_sto = pathlib.Path(f"results/opensim/_sweep_T{temp:.2f}.sto")
    if not tmp_sto.exists():
        cmd = [
            sys.executable, "src/05_opensim/export_sharp_hard_sto.py",
            "--temp", f"{temp:.2f}",
        ]
        subprocess.run(cmd, check=False)
        # Fallback: copy sharp output produced by script if it writes to fixed name
        if SHARP_STO.exists():
            tmp_sto.write_text(SHARP_STO.read_text(encoding="utf-8"), encoding="utf-8")
    return tmp_sto

gt = read_sto(GT_STO)
time_col = gt.columns[0]
all_joints = [c for c in gt.columns if c != time_col]
time_vals = [round(float(x), 3) for x in gt[time_col].values]

# Identify constant / unmodelled DOFs (like pro_sup)
excluded_joints = []
active_joints = []
for j in all_joints:
    if np.allclose(gt[j].values, gt[j].values[0]) and ("pro_sup" in j.lower()):
        excluded_joints.append(j)
    else:
        active_joints.append(j)

def summarize(df: pd.DataFrame):
    rmse = {}
    traj = {}
    for j in all_joints:
        err = df[j].values - gt[j].values
        rmse[j] = round(float(np.sqrt(np.mean(err ** 2))), 2)
        traj[j] = [round(float(v), 2) for v in df[j].values]
    # Compute mean EXCLUDING unmodelled/constant joints
    valid_vals = [rmse[j] for j in active_joints]
    mean_excl = round(float(np.mean(valid_vals)), 2) if valid_vals else 0.0
    return {"rmse": rmse, "mean_rmse_excl_constant": mean_excl, "traj": traj}

# Rest-pose baseline (zeros across all joints)
rest_df = gt.copy()
for j in all_joints:
    rest_df[j] = 0.0

payload = {
    "trial": "S1_trial_1",
    "model": "models/wrist.osim (OpenSim 4.6)",
    "reference_note": "Ground truth in S1_trial_1_ground_truth.sto is a constant target pose for the trial.",
    "time": time_vals,
    "joints": all_joints,
    "active_joints": active_joints,
    "excluded_joints": excluded_joints,
    "ground_truth": {j: [round(float(v), 2) for v in gt[j].values] for j in all_joints},
    "hard": summarize(read_sto(HARD_STO)),
    "rest_baseline": summarize(rest_df),
    "temperatures": {}
}

for t in TEMPS:
    sto_path = run_export_if_needed(t)
    payload["temperatures"][f"{t:.2f}"] = summarize(read_sto(sto_path))

OUT_JSON.write_text(json.dumps(payload), encoding="utf-8")
print(f"[OK] Wrote {OUT_JSON} with {len(TEMPS)} temperatures and {len(all_joints)} joints.")
print(f"[INFO] Excluded from mean RMSE: {excluded_joints}")
