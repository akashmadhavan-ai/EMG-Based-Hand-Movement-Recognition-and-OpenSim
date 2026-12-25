from pathlib import Path
import json
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
CSV_DIR = RESULTS_DIR / "CSV"
FIGURES_DIR = RESULTS_DIR / "figures"

app = FastAPI(title="MyoAudit Interactive API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")


@app.get("/api/health")
def health():
    return {"status": "ok", "project": "MyoAudit"}


@app.get("/api/manifest")
def get_manifest():
    manifest_path = RESULTS_DIR / "myoaudit_manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="myoaudit_manifest.json not found")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


@app.get("/api/metrics/edge")
def get_edge_benchmark():
    path = CSV_DIR / "tinymyo_edge_benchmark.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="tinymyo_edge_benchmark.csv not found")
    return pd.read_csv(path).to_dict(orient="records")


@app.get("/api/metrics/mae")
def get_mae_loss():
    path = CSV_DIR / "tinymyo_mae_pretrain_loss.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="tinymyo_mae_pretrain_loss.csv not found")
    return pd.read_csv(path).to_dict(orient="records")

@app.get("/api/arm26/top3")
def get_arm26_top3(movement: str | None = None):
    """
    Returns OpenSim 4.6 Arm26 forward-dynamics kinematics & muscle forces
    for top-3 movements (M13, M14, M17). Optional ?movement=M13 filter.
    """
    path = CSV_DIR / "arm26_top3_movements_sim.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="arm26_top3_movements_sim.csv not found")

    df = pd.read_csv(path)
    if movement:
        mv = movement.upper()
        filtered = df[df["movement"].str.upper() == mv]
        if filtered.empty:
            raise HTTPException(status_code=404, detail=f"Movement '{mv}' not found")
        return {
            "movement": mv,
            "label": str(filtered["label"].iloc[0]),
            "trial_number": int(filtered["trial_number"].iloc[0]),
            "sample_count": len(filtered),
            "frames": filtered[
                ["time_s", "elbow_angle_deg", "bic_long_force_N", "tri_long_force_N"]
            ].to_dict(orient="records"),
        }

    # Grouped payload for easy dropdown switching in React + Three.js
    grouped = {}
    for mv, grp in df.groupby("movement", sort=False):
        grouped[str(mv)] = {
            "movement": str(mv),
            "label": str(grp["label"].iloc[0]),
            "trial_number": int(grp["trial_number"].iloc[0]),
            "sample_count": len(grp),
            "frames": grp[
                ["time_s", "elbow_angle_deg", "bic_long_force_N", "tri_long_force_N"]
            ].to_dict(orient="records"),
        }
    return {"movements": list(grouped.keys()), "data": grouped}


@app.get("/api/arm26/single")
def get_arm26_single():
    """
    Returns single-trial Arm26 simulation (S1, M1, Trial 1) including
    sEMG flexor/extensor activation envelopes and elbow angular velocity.
    """
    path = CSV_DIR / "arm26_emg_S1_M1_T1.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="arm26_emg_S1_M1_T1.csv not found")

    df = pd.read_csv(path)
    return {
        "trial": "S1_M1_T1",
        "sample_count": len(df),
        "frames": df.to_dict(orient="records"),
    }