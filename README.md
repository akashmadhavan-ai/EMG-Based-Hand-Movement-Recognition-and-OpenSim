# EMG-Based Hand Movement Recognition and OpenSim Analysis

**Researcher:** Akash Madhavan  
**Project Status:** Stage 3 Complete (Calibration Study + Single-Trial Inspector Demo)  
**Target Conference (Phase 4):** IEEE EMBC 2027  
**Repository Visibility:** Public

[Live Project Page](https://akashmadhavan-ai.github.io/EMG-Based-Hand-Movement-Recognition-and-OpenSim/) • [Source Code](https://github.com/akashmadhavan-ai/EMG-Based-Hand-Movement-Recognition-and-OpenSim)

---

## 1. Project Overview

This research project evaluates surface Electromyography (sEMG) hand movement recognition using a five-subject subset of **NinaPro DB2 (Exercise 1)**, answering one practical question: **how much does 1–3 repetitions of user calibration improve accuracy for a new prosthetic user?**

The pipeline enforces leak-free evaluation protocols, train-only Z-score normalization, SHA-256 provenance manifests, and direct comparison between classical baselines (Random Forest, LDA) and a `TinyMyo`-inspired Transformer (`PyTorch`). It also includes an interactive **Streamlit Single-Trial Inspector** and archived **OpenSim 4.6 (`Arm26`)** kinematic smoke-test assets.

---

## 2. Dataset & Provenance

**Dataset:** NinaPro DB2 (Exercise 1)  
**Official Documentation:** https://ninapro.hevs.ch/instructions/DB2.html

| Parameter | Configuration |
| :--- | ---: |
| Subjects | 5 (`S1–S5`) |
| EMG channels | 12 |
| Movement labels | 17 (`M1–M17`) |
| Repetitions per movement | 6 |
| Sampling frequency | 2000 Hz |
| Total trials | 510 |
| Sliding windows (`400` samples, `STEP_SIZE=100`) | 41,927 |

- **Boundaries provenance SHA-256 (`results/CSV/multisubject_trial_boundaries.csv`):**  
  `f88dbe231d7c626d9d39162048aa610de4282caacf4e1ad403771e439d362afb`
- Findings apply strictly to this five-subject supervised calibration subset and **must not** be interpreted as 40-subject subject-independent performance. Original dataset redistribution remains subject to NinaPro DB2's terms.

---

## 3. Methodology

### 3.1 Signal Processing & Normalization
- 4th-order zero-phase Butterworth bandpass filter (`20–450 Hz`) applied to 12-channel sEMG.
- **Stage 2 Calibration Split (`3 + 1 + 1`):** For each test subject `S_t`, 1 separate validation subject `S_v` is used exclusively for tuning/early stopping, and the remaining 3 subjects form the training set.
- **Train-only Z-score normalization:** Mean and standard deviation are fit strictly on the 3 training subjects and reused unchanged across `S_v`, `S_t`, and all `k ∈ {0, 1, 2, 3}`.

### 3.2 Models Benchmarked
- **Random Forest (`RMS + MAV`, 24 features, 200 trees)**
- **Linear Discriminant Analysis (`LDA`, `RMS + MAV`, 24 features)**
- **`TinyMyoNet` (PyTorch):** Lightweight `Conv1d` patch embedding + 2-layer Transformer Encoder. In Stage 2 calibration, the exact same `k = 0` checkpoint is head-only fine-tuned on repetitions `1..k` using hyperparameters rehearsed on `S_v`.

---

## 4. Stage 2 Results: 3+1+1 User Calibration (`k = 0..3`)

Evaluated strictly on fixed held-out repetitions **`{4, 5, 6}`** of each test subject (`S1–S5`), averaged across **3 random seeds (`42, 43, 44`)**:

| Calibration Reps (`k`) | Random Forest (`RMS+MAV`) | `TinyMyo` (head-only FT) | LDA (`RMS+MAV`) |
| :---: | :---: | :---: | :---: |
| **`0`** (zero test-subject data) | `24.58%` | `17.91%` | `18.43%` |
| **`1`** | `65.75%` | `44.58%` | `30.59%` |
| **`2`** | `82.48%` | `57.12%` | `36.08%` |
| **`3`** | **`91.64%`** | **`65.10%`** | **`43.92%`** |

### Per-Subject Mean Trial Accuracy (`k = 3`, Fixed Reps `{4, 5, 6}`)

| Test Subject | Random Forest (`k=3`) | `TinyMyo` (`k=3`) | LDA (`k=3`) |
| :---: | :---: | :---: | :---: |
| **S1** | `96.73%` | `67.98%` | `52.94%` |
| **S2** | `88.24%` | `54.90%` | `47.06%` |
| **S3** | `85.62%` | `71.24%` | `43.14%` |
| **S4** | `94.77%` | `54.90%` | `21.57%` |
| **S5** | `92.81%` | `76.47%` | `54.90%` |

![Exploratory User Calibration Curve](results/stage2_calibration_3plus1/calibration_curve.png)

**Key Finding:** With only `1–3` calibration repetitions per movement on 12-channel forearm sEMG, a simple **Random Forest on RMS+MAV features** outperformed a head-only fine-tuned Transformer by **`+26.5 pp` at `k = 3`** (`91.64%` vs. `65.10%`). Every subject improved monotonically with calibration.

---

## 5. Stage 3: Single-Trial sEMG Inspector Demo

A lightweight local **Streamlit** app (`app/single_trial_inspector.py`) lets you pick any held-out trial from repetitions `{4, 5, 6}` of `S1–S5` and inspect the filtered 12-channel waveform, canonical movement label (`config/ninapro_db2_e1_labels.py`), leak-free split confirmation, Random Forest (`k=3`) verdict, and top-5 class probabilities.

![Stage 3 Inspector Controls and Verdict](results/stage3_demo/single_trial_inspector_S1_M1_rep4_1.png)
![Stage 3 Inspector 12-Channel Waveform and Top-5 Probabilities](results/stage3_demo/single_trial_inspector_S1_M1_rep4_2.png)

---

## 6. Prior Audits & Honest Negative Results

### 6.1 Phase 1 & Phase 2 — Zero-Shot Nested LOSO (`510` Trials, `k = 0`)
- **Phase 1 Random Forest (`RMS+MAV`, LOSO):** `28.63%` mean accuracy (`21.13%` macro-F1; automated manifest reference `29.02%`).
- **Phase 2a `TinyMyo` (no warmup):** `29.80%` trial accuracy (`[26.00%, 33.91%]` Wilson 95% CI, `26.38%` macro-F1, shuffle control `9.02%` PASSED vs. `5.88%` chance).
- **Phase 2b `TinyMyo` (5-epoch warmup):** `28.24%` trial accuracy (`[24.50%, 32.29%]`, `23.65%` macro-F1, shuffle control `7.06%` PASSED).

![Confusion Matrix](results/plots/confusion_matrix_audited.png)

### 6.2 What Did *Not* Work (Documented Honestly)
1. **Raw-waveform Masked Autoencoding (MAE) plateaued:** Reconstruction loss stalled quickly (`masked_MSE`: `1.014 → 0.988`), so `full_ft` (`27.45%`) did not beat `scratch` (`28.24%`) and `linear_probe` dropped to `21.76%` (though it recovered small non-zero recall on `M3`, `M5`, `M8`).
2. **Severe zero-shot class collapse:** With only 3 training subjects per fold, `M2–M5` collapsed to `0%` recall and `M9` absorbed `40.0%` of `M10` and `M11`.
3. **INT8 CPU Quantization tradeoff:** Dynamic INT8 quantization reduced model size (`0.376 MB → 0.280 MB`) but *increased* CPU latency (`0.886 ms → 1.705 ms`) on this small Transformer.
4. **OpenSim `Arm26` scope mismatch (archived):** The `Arm26` model only exposes shoulder/elbow coordinates (`r_shoulder_elev`, `r_elbow_flex`), not finger/wrist DOFs. The cosine-ramped `.mot` exports (`M13`, `M14`, `M17`) and `M17 → M12` error study are retained strictly as archived kinematic smoke-test assets in `results/opensim_mot_audited/`.

---

## 7. Reproduction Commands

```powershell

# Stage 2: 3+1+1 Calibration Experiment (Colab T4 GPU recommended, ~8–15 min)
python src/04_tinymyo/eval_calibration_3plus1.py

# Stage 3: Launch Local Single-Trial sEMG Inspector
streamlit run app/single_trial_inspector.py

# Prior Phase 2 Audits
python src/04_tinymyo/eval_trial_level_loso.py
python src/04_tinymyo/analyze_trial_errors.py   
```

## 8. Research Gap Analysis & Phase 4 Roadmap (IEEE EMBC 2027)

**Proposed Title:** *"Cross-Subject Surface Electromyography-Based Hand Movement Recognition: Subject Diversity, Representation Learning, and Few-Shot Calibration"*

### Track A — IEEE EMBC 2027 (Active Research Focus)

Core questions: **(RQ1)** How does training-subject diversity (`5 → 10 → 20 → 39` subjects) affect subject-independent performance? **(RQ2)** Can deep learning/self-supervised representations beat classical feature engineering? **(RQ3)** How much does `k = 1..3` subject-specific calibration help across all 40 subjects? *(Primary metric locked before experiments: **Macro-F1**.)*

| **Milestone / Gap** | **Focus** | **Priority** |
| -------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | ------------ |
| **M1 (`TASK-P4-001`)** | Phase 2 baseline audit, reconcile Phase 1 discrepancy (`28.63%` vs. `29.02%`), freeze configs (`research/configurations/*.yaml`) | Critical |
| **M2 (`GAP-001`)** | Expand from 5 subjects to all **40 NinaPro DB2 subjects** (`EXP-001..004` scaling curve) | Critical |
| **M3–M4 (`GAP-002`, `GAP-003`)** | Feature ablations (`RMS+MAV`, Hudgins TD, MDF/MNF, time-frequency) & window ablations (`100–400 ms`) | High |
| **M5 (`GAP-004`)** | 40-subject calibration expansion (`k = 0..3` on fixed reps `{4, 5, 6}`) | Very High |
| **M6 (`GAP-005`)** | Conditional SSL pretraining (RMS-envelope, STFT, contrastive) with random-frozen-encoder control | High |
| **M7 (`GAP-006..008`)** | Paired Wilcoxon signed-rank tests, 95% CIs, ECE/Brier confidence calibration, CPU/GPU latency | Critical |
| **M8** | Paper drafting and reproducible artifact bundle | Critical |

### Track B — Post-EMBC ("Later")

- **EMG-to-Kinematics (`GAP-009`):** Validate joint-angle regression against CyberGlove reference data and map to a full hand/arm model (`nishbo/ms_arm_and_hand`).
- Explore lower-limb sEMG/musculoskeletal datasets and a decoupled interactive platform (React / Three.js / FastAPI).

## 9. Implementation Status

| **Component** | **Status** |
| -------------------------------------------------------------------------- | ----------- |
| Dataset inspection, `20–450 Hz` filtering & SHA-256 boundaries | Implemented |
| Phase 1 & Phase 2 Nested LOSO + Shuffle Negative Controls | Implemented |
| Stage 2 `3+1+1` Calibration (`k=0..3`, RF/TinyMyo/LDA, 3 seeds) | Implemented |
| Stage 3 Streamlit Single-Trial Inspector (`app/single_trial_inspector.py`) | Implemented |
| Archived OpenSim 4.6 `Arm26` `.mot` smoke-test assets | Archived |
| **Phase 4 (`TASK-P4-001`):** Baseline audit & frozen YAML configs | Next |
| **Phase 4 (`M2–M8`):** 40-subject expansion for IEEE EMBC 2027 | Planned |

## Researcher

**Akash Madhavan**

B.Tech – Artificial Intelligence and Data Science (AI & DS)

Diploma – Computer Engineering

*Research interests: Applied AI/ML, Biomedical Signal Processing, Surface Electromyography (sEMG), Human Movement Recognition, Musculoskeletal Simulation (OpenSim).*

*Disclaimer: This project is strictly for research and educational purposes. It is not a clinically validated system and must not be used for medical diagnosis, treatment decisions, or patient care.*