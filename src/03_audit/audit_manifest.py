"""
src/audit_manifest.py
PhysioWorld-style governance wrapper for MyoAudit (D:\\OpenSim_Project).
Handles leak-free LOSO scaling, guarded evaluation checks, and SHA-256 provenance.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler


def load_spec(spec_path: str | Path = "configs/myoaudit_spec.json") -> dict:
    """Load the declarative experiment specification JSON."""
    path = Path(spec_path)
    if not path.exists():
        raise FileNotFoundError(f"Spec file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: str | Path) -> str | None:
    """Return the 64-char SHA-256 hex digest of a file (or None if missing)."""
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_no_subject_leakage(
    train_subjects: Iterable[str | int],
    test_subjects: Iterable[str | int],
) -> None:
    """Fail immediately if any subject appears in both train and test splits."""
    overlap = set(train_subjects) & set(test_subjects)
    assert not overlap, f"Subject leakage detected! Overlapping IDs: {sorted(overlap)}"


def fit_transform_loso(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Leak-free Z-score normalization (Stage 3).
    Fits mean/std STRICTLY on X_train, then transforms X_test.
    """
    scaler = StandardScaler()
    X_train_z = scaler.fit_transform(X_train)
    X_test_z = scaler.transform(X_test)

    assert np.isfinite(X_train_z).all(), "Non-finite values (NaN/Inf) found in X_train_z!"
    assert np.isfinite(X_test_z).all(), "Non-finite values (NaN/Inf) found in X_test_z!"
    return X_train_z, X_test_z, scaler


def write_manifest(
    spec_path: str | Path = "configs/myoaudit_spec.json",
    input_data_path: str | Path | None = None,
    output_mot_path: str | Path | None = None,
    metrics: dict | None = None,
    manifest_out: str | Path = "results/myoaudit_manifest.json",
) -> Path:
    """Write an auditable SHA-256 provenance manifest JSON."""
    spec = load_spec(spec_path)
    out_path = Path(manifest_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "spec_path": str(spec_path),
        "config_sha256": sha256_file(spec_path),
        "spec_snapshot": spec,
        "artifacts": {
            "input_data": {
                "path": str(input_data_path) if input_data_path else None,
                "sha256": sha256_file(input_data_path) if input_data_path else None,
            },
            "output_mot": {
                "path": str(output_mot_path) if output_mot_path else None,
                "sha256": sha256_file(output_mot_path) if output_mot_path else None,
            },
        },
        "metrics": metrics or {},
    }

    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    # Quick standalone smoke test using synthetic arrays
    X_tr = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
    X_te = np.array([[2.5, 3.5]])

    assert_no_subject_leakage(["S2", "S3"], ["S1"])
    X_tr_z, X_te_z, _ = fit_transform_loso(X_tr, X_te)

    print("Leak-free check passed!")
    print("X_train_z mean:", np.round(X_tr_z.mean(axis=0), 6))
    print("X_test_z:", np.round(X_te_z, 4))

    if Path("configs/myoaudit_spec.json").exists():
        saved = write_manifest(
            spec_path="configs/myoaudit_spec.json",
            metrics={"LOO_acc": 0.8980, "LOSO_acc": 0.2863},
        )
        print(f"Manifest written to: {saved}")
    else:
        print("Create configs/myoaudit_spec.json to generate the manifest.")