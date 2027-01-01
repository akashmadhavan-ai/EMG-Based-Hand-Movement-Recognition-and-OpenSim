import json
import pathlib
import subprocess
import sys
import numpy as np
import pandas as pd

TEMPS = [round(0.35 + 0.05 * i, 2) for i in range(14)]  # 0.35 .. 1.00
OUT_JSON = pathlib.Path("docs/data/rmse_sweep.json")
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

SWEEP_DIR = pathlib.Path("results/opensim/_sweep_tmp")
SWEEP_DIR.mkdir(parents=True, exist_ok=True)

GT_STO = pathlib.Path("results/opensim/S1_trial_1_ground_truth.sto")
HARD_STO = SWEEP_DIR / "S1_trial_1_hard.sto"

def read_sto(path: pathlib.Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8").splitlines()
    end_idx = next(i for i, l in enumerate(lines) if l.strip().lower() == "endheader")
    return pd.read_csv(path, sep=r"\s+", skiprows=end_idx + 1)

def export_temp(temp: float) -> pathlib.Path:
    out_sto = SWEEP_DIR / f"S1_trial_1_T{temp:.2f}.sto"
    cmd = [
        sys.executable,
        "src/05_opensim/export_sharp_hard_sto.py",
        "--temp", f"{temp:.2f}",
        "--out", str(out_sto),
        "--hard-out", str(HARD_STO),
    ]
    subprocess.run(cmd, check=True)
    if not out_sto.exists():
        raise FileNotFoundError(f"Expected output not created: {out_sto}")
    return out_sto

gt = read_sto(GT_STO)
time_col = gt.columns[0]
all_joints = [c for c in gt.columns if c != time_col]
time_vals = [round(float(x), 3) for x in gt[time_col].values]

excluded_joints = [j for j in all_joints if j.lower() == "pro_sup"]
active_joints = [j for j in all_joints if j not in excluded_joints]

def summarize(df: pd.DataFrame):
    rmse = {}
    traj = {}
    for j in all_joints:
        err = df[j].values - gt[j].values
        rmse[j] = round(float(np.sqrt(np.mean(err ** 2))), 2)
        traj[j] = [round(float(v), 2) for v in df[j].values]
    valid_vals = [rmse[j] for j in active_joints]
    mean_excl = round(float(np.mean(valid_vals)), 2) if valid_vals else 0.0
    return {"rmse": rmse, "mean_rmse_excl_pro_sup": mean_excl, "traj": traj}

rest_df = gt.copy()
for j in all_joints:
    rest_df[j] = 0.0

temperatures = {}
for t in TEMPS:
    sto_path = export_temp(t)
    temperatures[f"{t:.2f}"] = summarize(read_sto(sto_path))

payload = {
    "trial": "S1_trial_1",
    "model": "models/wrist.osim (OpenSim 4.6)",
    "reference_note": (
        "Ground truth in S1_trial_1_ground_truth.sto is a constant target pose "
        "(0 deg on 5 of 7 active joints), which favors a rest-pose (all-zeros) baseline. "
        "All temperatures T=0.35..1.00 are exported through the same pipeline."
    ),
    "time": time_vals,
    "joints": all_joints,
    "active_joints": active_joints,
    "excluded_joints": excluded_joints,
    "ground_truth": {j: [round(float(v), 2) for v in gt[j].values] for j in all_joints},
    "hard": summarize(read_sto(HARD_STO)),
    "rest_baseline": summarize(rest_df),
    "temperatures": temperatures,
}

OUT_JSON.write_text(json.dumps(payload), encoding="utf-8")
print(f"\n[OK] Wrote {OUT_JSON} ({len(TEMPS)} temperatures, uniform exporter, check=True).")
print(f"[INFO] Excluded from mean RMSE: {excluded_joints}")
print(f"[INFO] Rest-pose mean RMSE (excl. pro_sup): {payload['rest_baseline']['mean_rmse_excl_pro_sup']} deg")
