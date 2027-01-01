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

TRIALS = [
    # --- S1 ---
    {
        "subject": "S1",
        "movement": "Thumb up (trial_id 1)",
        "trial_id": 1,
        "logits": pathlib.Path("results/eval_logits/S1_eval_logits.npz"),
        "gt_sto": pathlib.Path("results/opensim/S1_trial_1_ground_truth.sto"),
    },
    {
        "subject": "S1",
        "movement": "Wrist flexion (rep 3, trial_id 75)",
        "trial_id": 75,
        "logits": pathlib.Path("results/eval_logits/S1_eval_logits.npz"),
        "gt_sto": pathlib.Path("results/opensim/S1_wrist_flexion_ground_truth.sto"),
    },
    {
        "subject": "S1",
        "movement": "Fist (rep 3, trial_id 33)",
        "trial_id": 33,
        "logits": pathlib.Path("results/eval_logits/S1_eval_logits.npz"),
        "gt_sto": pathlib.Path("results/opensim/S1_fist_ground_truth.sto"),
    },
    # --- S6 ---
    {
        "subject": "S6",
        "movement": "Wrist flexion (rep 3, trial_id 75)",
        "trial_id": 75,
        "logits": pathlib.Path("results/eval_logits/S6_eval_logits.npz"),
        "gt_sto": pathlib.Path("results/opensim/S6_wrist_flexion_ground_truth.sto"),
    },
    {
        "subject": "S6",
        "movement": "Fist (rep 3, trial_id 33)",
        "trial_id": 33,
        "logits": pathlib.Path("results/eval_logits/S6_eval_logits.npz"),
        "gt_sto": pathlib.Path("results/opensim/S6_fist_ground_truth.sto"),
    },
    # --- S11 ---
    {
        "subject": "S11",
        "movement": "Wrist flexion (rep 3, trial_id 75)",
        "trial_id": 75,
        "logits": pathlib.Path("results/eval_logits/S11_eval_logits.npz"),
        "gt_sto": pathlib.Path("results/opensim/S11_wrist_flexion_ground_truth.sto"),
    },
    {
        "subject": "S11",
        "movement": "Fist (rep 3, trial_id 33)",
        "trial_id": 33,
        "logits": pathlib.Path("results/eval_logits/S11_eval_logits.npz"),
        "gt_sto": pathlib.Path("results/opensim/S11_fist_ground_truth.sto"),
    },
]

def read_sto(path: pathlib.Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8").splitlines()
    end_idx = next(i for i, l in enumerate(lines) if l.strip().lower() == "endheader")
    return pd.read_csv(path, sep=r"\s+", skiprows=end_idx + 1)


def export_temp(trial: dict, temp: float, hard_sto: pathlib.Path) -> pathlib.Path:
    tag = f"{trial['subject']}_id{trial['trial_id']}"
    out_sto = SWEEP_DIR / f"{tag}_T{temp:.2f}.sto"
    cmd = [
        sys.executable,
        "src/05_opensim/export_sharp_hard_sto.py",
        "--logits", str(trial["logits"]),
        "--gt-sto", str(trial["gt_sto"]),
        "--trial-id", str(trial["trial_id"]),
        "--temp", f"{temp:.2f}",
        "--out", str(out_sto),
        "--hard-out", str(hard_sto),
    ]
    subprocess.run(cmd, check=True)
    if not out_sto.exists():
        raise FileNotFoundError(f"Expected output not created: {out_sto}")
    return out_sto


def summarize(df: pd.DataFrame, gt: pd.DataFrame, all_joints: list[str], active_joints: list[str]):
    rmse, traj = {}, {}
    for j in all_joints:
        err = df[j].values - gt[j].values
        rmse[j] = round(float(np.sqrt(np.mean(err ** 2))), 2)
        traj[j] = [round(float(v), 2) for v in df[j].values]
    valid_vals = [rmse[j] for j in active_joints]
    mean_excl = round(float(np.mean(valid_vals)), 2) if valid_vals else 0.0
    return {"rmse": rmse, "mean_rmse_excl_pro_sup": mean_excl, "traj": traj}


trials_payload: dict[str, dict[str, dict]] = {}
for tr in TRIALS:
    if not tr["gt_sto"].exists() or not tr["logits"].exists():
        print(f"[SKIP] Missing inputs for {tr['subject']} / {tr['movement']}: {tr['gt_sto']}")
        continue

    gt = read_sto(tr["gt_sto"])
    time_col = gt.columns[0]
    all_joints = [c for c in gt.columns if c != time_col]
    excluded_joints = [j for j in all_joints if j.lower() == "pro_sup"]
    active_joints = [j for j in all_joints if j not in excluded_joints]
    time_vals = [round(float(x), 3) for x in gt[time_col].values]

    hard_sto = SWEEP_DIR / f"{tr['subject']}_id{tr['trial_id']}_hard.sto"
    temperatures = {}
    for t in TEMPS:
        sto_path = export_temp(tr, t, hard_sto)
        temperatures[f"{t:.2f}"] = summarize(read_sto(sto_path), gt, all_joints, active_joints)

    rest_df = gt.copy()
    for j in all_joints:
        rest_df[j] = 0.0

    rest_summary = summarize(rest_df, gt, all_joints, active_joints)
    trials_payload.setdefault(tr["subject"], {})[tr["movement"]] = {
        "trial_id": tr["trial_id"],
        "reference_note": (
            f"Ground truth from {tr['gt_sto'].name}. "
            f"All temperatures T=0.35..1.00 exported uniformly. "
            f"Excluded from mean RMSE: {', '.join(excluded_joints) or 'none'}."
        ),
        "time": time_vals,
        "joints": all_joints,
        "active_joints": active_joints,
        "excluded_joints": excluded_joints,
        "ground_truth": {j: [round(float(v), 2) for v in gt[j].values] for j in all_joints},
        "hard": summarize(read_sto(hard_sto), gt, all_joints, active_joints),
        "rest_baseline": rest_summary,
        "temperatures": temperatures,
    }
    print(f"[INFO] {tr['subject']} | {tr['movement']} | rest RMSE (excl. pro_sup): {rest_summary['mean_rmse_excl_pro_sup']} deg")

if not trials_payload:
    raise RuntimeError("No valid trials found to export.")

payload = {
    "model": "models/wrist.osim (OpenSim 4.6)",
    "trials": trials_payload,
}

OUT_JSON.write_text(json.dumps(payload), encoding="utf-8")
total = sum(len(v) for v in trials_payload.values())
print(f"\n[OK] Wrote {OUT_JSON} ({total} trial(s), {len(TEMPS)} temperatures each, uniform exporter, check=True).")
