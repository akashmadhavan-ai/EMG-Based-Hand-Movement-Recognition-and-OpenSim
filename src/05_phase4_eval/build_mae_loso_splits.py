"""Strict LOSO split & MAE pretraining pool generator (Item 13).

Guarantees:
  - Held-out test subject(s) are strictly excluded from BOTH:
      1. The unlabeled MAE pretraining pool
      2. The supervised fine-tuning / normalization pool
  - Hard assertions raise RuntimeError on any subject overlap
  - Outputs a reproducible JSON + CSV manifest with SHA-256 checksums
  - Defines clean ablation flags (backbone, Hudgins features, augmentation)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import config


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_no_leakage(
    pretrain_pool: list[str],
    train_pool: list[str],
    val_pool: list[str],
    test_subjects: list[str],
    fold_label: str,
) -> None:
    """Hard assertion: zero overlap between test_subjects and any training/pretraining pool."""
    test_set = set(test_subjects)
    pretrain_overlap = test_set.intersection(pretrain_pool)
    train_overlap = test_set.intersection(train_pool)
    val_overlap = test_set.intersection(val_pool)

    if pretrain_overlap:
        raise RuntimeError(f"[{fold_label}] LEAKAGE in MAE pretraining pool: {sorted(pretrain_overlap)}")
    if train_overlap:
        raise RuntimeError(f"[{fold_label}] LEAKAGE in supervised train pool: {sorted(train_overlap)}")
    if val_overlap:
        raise RuntimeError(f"[{fold_label}] LEAKAGE in validation pool: {sorted(val_overlap)}")

    # Ensure val and train are also disjoint
    tv_overlap = set(train_pool).intersection(val_pool)
    if tv_overlap:
        raise RuntimeError(f"[{fold_label}] Overlap between train and val pools: {sorted(tv_overlap)}")


def build_clean_mae_loso_splits(
    all_subjects: tuple[str, ...] = config.ALL_SUBJECTS,
    outer_subjects: tuple[str, ...] | None = None,
    n_val_subjects: int = 4,
    seed: int = config.RANDOM_SEED,
) -> list[dict]:
    """Build strict LOSO folds with leak-free MAE pretraining pools.

    For each held-out test subject:
      - pretrain_pool: all remaining 39 subjects (test subject strictly excluded)
      - val_pool: deterministic slice of n_val_subjects from the 39
      - train_pool: remaining (39 - n_val_subjects) subjects
    """
    import numpy as np

    target_outer = outer_subjects if outer_subjects is not None else all_subjects
    rng = np.random.default_rng(seed)
    folds = []

    for fold_idx, test_subj in enumerate(target_outer, start=1):
        remaining = [s for s in all_subjects if s != test_subj]

        # Deterministic shuffle for inner train/val split
        perm = rng.permutation(len(remaining))
        shuffled = [remaining[i] for i in perm]
        val_pool = sorted(shuffled[:n_val_subjects])
        train_pool = sorted(shuffled[n_val_subjects:])
        pretrain_pool = sorted(remaining)

        fold_label = f"fold_{fold_idx:02d}_{test_subj}"
        verify_no_leakage(
            pretrain_pool=pretrain_pool,
            train_pool=train_pool,
            val_pool=val_pool,
            test_subjects=[test_subj],
            fold_label=fold_label,
        )

        pool_hash = sha256_text(",".join(pretrain_pool))[:16]
        folds.append(
            {
                "fold": fold_idx,
                "fold_label": fold_label,
                "test_subject": test_subj,
                "n_pretrain_subjects": len(pretrain_pool),
                "n_train_subjects": len(train_pool),
                "n_val_subjects": len(val_pool),
                "pretrain_pool_sha256_16": pool_hash,
                "pretrain_pool": pretrain_pool,
                "train_pool": train_pool,
                "val_pool": val_pool,
            }
        )
    return folds


def build_ablation_matrix() -> list[dict]:
    """Clean 2x2x2-style ablation grid isolating backbone, Hudgins features, and augmentation."""
    return [
        {"ablation_id": "A0_baseline_raw",      "mae_pretrain": False, "hudgins_feats": False, "augmentation": False},
        {"ablation_id": "A1_mae_only",          "mae_pretrain": True,  "hudgins_feats": False, "augmentation": False},
        {"ablation_id": "A2_hudgins_only",      "mae_pretrain": False, "hudgins_feats": True,  "augmentation": False},
        {"ablation_id": "A3_aug_only",          "mae_pretrain": False, "hudgins_feats": False, "augmentation": True},
        {"ablation_id": "A4_mae_hudgins",       "mae_pretrain": True,  "hudgins_feats": True,  "augmentation": False},
        {"ablation_id": "A5_mae_aug",           "mae_pretrain": True,  "hudgins_feats": False, "augmentation": True},
        {"ablation_id": "A6_mae_hudgins_aug",   "mae_pretrain": True,  "hudgins_feats": True,  "augmentation": True},
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free MAE LOSO split manifest")
    parser.add_argument(
        "--scope",
        choices=["outer8", "full40"],
        default="full40",
        help="Generate splits for the 8 outer subjects or all 40 subjects",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=config.RESULTS_DIR / "mae_loso_splits",
    )
    parser.add_argument("--n-val", type=int, default=4, help="Number of inner validation subjects per fold")
    args = parser.parse_args()

    outer = config.OUTER_TEST_SUBJECTS if args.scope == "outer8" else config.ALL_SUBJECTS
    folds = build_clean_mae_loso_splits(
        all_subjects=config.ALL_SUBJECTS,
        outer_subjects=outer,
        n_val_subjects=args.n_val,
    )
    ablations = build_ablation_matrix()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_json = args.out_dir / f"mae_loso_manifest_{args.scope}.json"
    summary_csv = args.out_dir / f"mae_loso_summary_{args.scope}.csv"
    ablation_csv = args.out_dir / "mae_ablation_matrix.csv"

    manifest_payload = {
        "scope": args.scope,
        "n_folds": len(folds),
        "n_total_subjects": config.TOTAL_SUBJECTS,
        "n_val_subjects": args.n_val,
        "seed": config.RANDOM_SEED,
        "leakage_checks_passed": True,
        "folds": folds,
    }
    manifest_json.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    summary_rows = [
        {k: v for k, v in f.items() if not isinstance(v, list)}
        for f in folds
    ]
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    pd.DataFrame(ablations).to_csv(ablation_csv, index=False)

    print(f"[OK] Generated {len(folds)} leak-free MAE LOSO folds (scope={args.scope})")
    print(f"[OK] Each fold: 1 test | {folds[0]['n_val_subjects']} val | {folds[0]['n_train_subjects']} train | {folds[0]['n_pretrain_subjects']} MAE pretrain")
    print(f"[OK] Saved JSON manifest -> {manifest_json}")
    print(f"[OK] Saved CSV summary   -> {summary_csv}")
    print(f"[OK] Saved ablation grid -> {ablation_csv}")


if __name__ == "__main__":
    main()
