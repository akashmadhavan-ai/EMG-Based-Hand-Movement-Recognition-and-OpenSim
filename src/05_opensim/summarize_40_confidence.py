from pathlib import Path
import numpy as np
import pandas as pd

def softmax(z: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = z / max(temp, 1e-6)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)

rows = []
for f in sorted(Path("results/eval_logits").glob("S*_eval_logits.npz"),
                key=lambda p: int(p.stem.split("_")[0][1:])):
    sid = f.stem.split("_")[0]
    logits = np.load(f)["logits"].astype(np.float64)
    p_soft = softmax(logits, 1.0).max(axis=1).mean()
    p_sharp = softmax(logits, 0.35).max(axis=1).mean()
    rows.append({"subject": sid, "n_windows": len(logits), "soft_T1_00": p_soft, "sharp_T0_35": p_sharp})

df = pd.DataFrame(rows)
out = Path("results/loso40_confidence_summary.csv")
df.to_csv(out, index=False)

print(f"\n=== 40-Subject Confidence Summary ({len(df)} subjects) ===")
print(f"Soft  (T=1.00): {df['soft_T1_00'].mean():.4f} +/- {df['soft_T1_00'].std():.4f}")
print(f"Sharp (T=0.35): {df['sharp_T0_35'].mean():.4f} +/- {df['sharp_T0_35'].std():.4f}")
print(f"[OK] Saved -> {out}\n")
