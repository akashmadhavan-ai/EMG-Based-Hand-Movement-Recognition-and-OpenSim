from pathlib import Path
import pandas as pd

CSV_PATH = Path("results/CSV/arm26_top3_movements_sim.csv")
OUT_DIR = Path("results/opensim")
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)

for mv, grp in df.groupby("movement", sort=False):
    grp = grp.sort_values("time_s")
    mot_path = OUT_DIR / f"{mv}_arm26.mot"
    n_rows = len(grp)

    header = [
        f"MyoAudit_{mv}_Arm26",
        "version=1",
        f"nRows={n_rows}",
        "nColumns=2",
        "inDegrees=yes",
        "endheader",
        "time\tr_elbow_flex",
    ]
    lines = [f"{r.time_s:.4f}\t{r.elbow_angle_deg:.4f}" for r in grp.itertuples(index=False)]
    mot_path.write_text("\n".join(header + lines) + "\n", encoding="utf-8")
    print(f"Wrote {mot_path} ({n_rows} frames)")
