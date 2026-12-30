from pathlib import Path
import numpy as np
import pandas as pd

for sto_path in sorted(Path("results/opensim").glob("*.sto")):
    lines = sto_path.read_text(encoding="utf-8").splitlines()
    end_idx = next(i for i, l in enumerate(lines) if l.strip().lower() == "endheader")
    header_lines = lines[:end_idx + 1]
    df = pd.read_csv(sto_path, sep=r"\s+", skiprows=end_idx + 1, engine="python")
    if "thumb_abd" in df.columns:
        df["thumb_abd"] = np.clip(df["thumb_abd"].astype(float), -45.0, 15.0)
        body = ["\t".join(df.columns)]
        for row in df.itertuples(index=False, name=None):
            body.append("\t".join(f"{v:.4f}" for v in row))
        sto_path.write_text("\n".join(header_lines + body) + "\n", encoding="utf-8")
        print(f"[OK] Clamped thumb_abd in {sto_path.name}")
