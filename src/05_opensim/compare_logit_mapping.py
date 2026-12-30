from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / max(temp, 1e-6)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def write_sto(out_path: Path, t: np.ndarray, coords: list[str], angles: np.ndarray) -> None:
    header = [
        out_path.stem,
        "version=1",
        f"nRows={len(t)}",
        f"nColumns={len(coords) + 1}",
        "inDegrees=yes",
        "endheader",
    ]
    body = ["\t".join(["time"] + coords)]
    for i in range(len(t)):
        row_vals = [f"{t[i]:.4f}"] + [f"{angles[i, j]:.4f}" for j in range(len(coords))]
        body.append("\t".join(row_vals))
    out_path.write_text("\n".join(header + body) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Compare soft, temperature-scaled, and hard top-1 EMG-to-.sto mappings.")
    p.add_argument("--logits", type=Path, default=Path("results/loso40_calibration/eval_logits/S1_eval_logits.npz"))
    p.add_argument("--temp", type=float, default=0.35, help="Softmax temperature (<1 sharpens probabilities)")
    p.add_argument("--out-dir", type=Path, default=Path("results/opensim"))
    args = p.parse_args()

    if not args.logits.exists():
        raise FileNotFoundError(f"Logits file not found: {args.logits}")

    data = np.load(args.logits, allow_pickle=True)
    print(f"[INFO] Keys in {args.logits.name}: {list(data.keys())}")

    # Expects a logits matrix of shape (N, C)
    logits_key = "logits" if "logits" in data else next(k for k in data.keys() if data[k].ndim == 2)
    logits = data[logits_key].astype(np.float64)

    p_soft = softmax(logits, temp=1.0)
    p_sharp = softmax(logits, temp=args.temp)
    p_hard = np.zeros_like(logits)
    p_hard[np.arange(len(logits)), np.argmax(logits, axis=1)] = 1.0

    # Summary confidence metrics
    print(f"[INFO] Mean max-prob | soft (T=1.00): {p_soft.max(axis=1).mean():.3f}"
          f" | sharp (T={args.temp:.2f}): {p_sharp.max(axis=1).mean():.3f}"
          f" | hard (top-1): {p_hard.max(axis=1).mean():.3f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out_dir / f"{args.logits.stem}_probs_comparison.npz",
        p_soft=p_soft,
        p_sharp=p_sharp,
        p_hard=p_hard,
    )
    print(f"[OK] Saved probability matrices -> {args.out_dir / f'{args.logits.stem}_probs_comparison.npz'}")


if __name__ == "__main__":
    main()
