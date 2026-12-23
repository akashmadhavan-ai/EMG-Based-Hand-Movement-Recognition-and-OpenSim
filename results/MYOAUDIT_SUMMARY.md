# MyoAudit Reproducibility & Audit Summary

- **Git Commit:** `eab5d75`
- **Generated (UTC):** `2026-12-23T11:48:20.007014+00:00`
- **Validation Scheme:** 5-fold LOSO (`S1`–`S5`, leakage-free per-subject z-score)

## Key Results
| Metric | Value |
|---|---|
| Random Forest Baseline (LOSO Trial Acc) | 28.63% |
| TinyMyo Hybrid + Hudgins + Aug (Mean LOSO Acc) | 37.84% (+9.21 pp) |
| TinyMyo Hybrid + Hudgins + Aug (Pooled Acc / Macro-F1) | 37.65% / 34.08% |
| OpenSim 4.6 Arm26 Elbow ROM | 0°–145° (damped, `1e-5` integrator) |

## Tracked Artifacts
Total verified CSV/PNG artifacts hashed: **65**
