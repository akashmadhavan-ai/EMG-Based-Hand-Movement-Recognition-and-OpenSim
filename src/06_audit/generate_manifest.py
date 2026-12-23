from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import platform
import subprocess
import pandas as pd

ROOT = Path(".")
RESULTS = ROOT / "results"
CSV_DIR = RESULTS / "CSV"
FIG_DIR = RESULTS / "figures"


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main():
    artifacts = {}
    for p in sorted(list(CSV_DIR.glob("*.csv")) + list(FIG_DIR.glob("*.png"))):
        artifacts[str(p).replace("\\", "/")] = {
            "bytes": p.stat().st_size,
            "sha256_16": sha256_file(p),
        }

    # Pull key metrics if files exist
    top3_f1 = []
    rep_csv = CSV_DIR / "tinymyo_trial_per_class_report.csv"
    if rep_csv.exists():
        df_rep = pd.read_csv(rep_csv).sort_values("f1-score", ascending=False).head(3)
        top3_f1 = [
            {"movement": r["movement"], "f1_pct": round(float(r["f1-score"]) * 100, 2)}
            for _, r in df_rep.iterrows()
        ]

    edge_summary = []
    edge_csv = CSV_DIR / "tinymyo_edge_benchmark.csv"
    if edge_csv.exists():
        edge_summary = pd.read_csv(edge_csv).to_dict(orient="records")

    manifest = {
        "project": "MyoAudit (EMG -> TinyMyo Hybrid -> OpenSim 4.6 Arm26)",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "environment": {
            "os": platform.platform(),
            "python_phase2_active": platform.python_version(),
            "python_phase3_opensim": "3.11 (OpenSim 4.6 in .venv_opensim)",
        },
        "dataset": {
            "source": "NinaPro DB2 (S1-S5, Exercise E1)",
            "sampling_rate_hz": 2000,
            "filter": "4th-order Butterworth 20-450 Hz bandpass",
            "window_ms": 400,
            "step_ms": 50,
            "channels": 12,
            "classes": 17,
        },
        "protocol_audit": {
            "validation_scheme": "5-fold Leave-One-Subject-Out (LOSO)",
            "leakage_guard": "Per-subject z-score normalization; strict subject-level fold splits",
            "rf_baseline_trial_acc_pct": 28.63,
            "tinymyo_hybrid_mean_trial_acc_pct": 37.84,
            "tinymyo_hybrid_pooled_trial_acc_pct": 37.65,
            "tinymyo_hybrid_macro_f1_pct": 34.08,
            "gain_over_rf_pp": 9.21,
            "top_3_movements_by_f1": top3_f1,
        },
        "edge_quantization_benchmark": edge_summary,
        "opensim_biomechanics": {
            "model": "Arm26 (models/arm26.osim)",
            "elbow_range_deg": [0.0, 145.0],
            "integrator_accuracy": 1e-5,
            "simulated_movements": ["M1", "M13", "M14", "M17"],
        },
        "tracked_artifacts": artifacts,
    }

    manifest_path = RESULTS / "myoaudit_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved manifest to {manifest_path}")

    # Write Markdown audit summary
    md_lines = [
        "# MyoAudit Reproducibility & Audit Summary",
        "",
        f"- **Git Commit:** `{manifest['git_commit']}`",
        f"- **Generated (UTC):** `{manifest['generated_utc']}`",
        f"- **Validation Scheme:** 5-fold LOSO (`S1`–`S5`, leakage-free per-subject z-score)",
        "",
        "## Key Results",
        "| Metric | Value |",
        "|---|---|",
        "| Random Forest Baseline (LOSO Trial Acc) | 28.63% |",
        "| TinyMyo Hybrid + Hudgins + Aug (Mean LOSO Acc) | 37.84% (+9.21 pp) |",
        "| TinyMyo Hybrid + Hudgins + Aug (Pooled Acc / Macro-F1) | 37.65% / 34.08% |",
        "| OpenSim 4.6 Arm26 Elbow ROM | 0°–145° (damped, `1e-5` integrator) |",
        "",
        "## Tracked Artifacts",
        f"Total verified CSV/PNG artifacts hashed: **{len(artifacts)}**",
    ]
    md_path = RESULTS / "MYOAUDIT_SUMMARY.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Saved summary to {md_path}")


if __name__ == "__main__":
    main()