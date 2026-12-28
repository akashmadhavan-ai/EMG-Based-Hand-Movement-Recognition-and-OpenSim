# EMG-Based Hand Movement Recognition and OpenSim Analysis

**Researcher:** Akash Madhavan  
**Project Status:** Phase 4 Complete (40-Subject NinaPro DB2: M1–M9 + Stage 3 Demo)  
**Repository Visibility:** Public

[Live Project Page](https://akashmadhavan-ai.github.io/EMG-Based-Hand-Movement-Recognition-and-OpenSim/) • [Source Code](https://github.com/akashmadhavan-ai/EMG-Based-Hand-Movement-Recognition-and-OpenSim)

---

## 1. Project Overview

This research project evaluates surface Electromyography (sEMG) hand movement recognition using **NinaPro DB2 (Exercise 1)**, answering two practical questions: **(1) how much does 1–3 repetitions of user calibration improve accuracy for a new prosthetic user?** and **(2) how do deep learning architectures (1D-CNN vs. Hybrid CNN-Transformer) and classical baselines (`Hudgins_TD` / `RMS+MAV`) perform across all 40 subjects?**

The pipeline enforces leak-free evaluation protocols, train-only / per-subject Z-score normalization, SHA-256 provenance manifests, statistical hypothesis testing (`M8`), and direct comparison between classical baselines (Random Forest, LDA), a `TinyMyo`-inspired Transformer (`PyTorch`), a 1D-CNN (`M6`/`M7`), and a Hybrid 1D-CNN + Transformer (`M9`). It also includes an interactive **Streamlit Single-Trial Inspector** and archived **OpenSim 4.6 (`Arm26`)** kinematic smoke-test assets.

---

## 2. Dataset & Provenance

**Dataset:** NinaPro DB2 (Exercise 1)  
**Official Documentation:** https://ninapro.hevs.ch/instructions/DB2.html

| Parameter | Stage 1–3 Subset | Phase 4 Expansion |
| :--- | ---: | ---: |
| Subjects | 5 (`S1–S5`) | 40 (`S1–S40`, 8 outer test subjects) |
| EMG channels | 12 | 12 |
| Movement labels | 17 (`M1–M17`) | 17 (`M1–M17`) |
| Repetitions per movement | 6 | 6 |
| Sampling frequency | 2000 Hz | 2000 Hz |
| Total trials | 510 | 4,080 |
| Sliding windows | 41,927 (`400` samples, `STEP_SIZE=100`) | 200 ms windows (`400` samples, `50%` overlap) |

- **Boundaries provenance SHA-256 (`results/CSV/multisubject_trial_boundaries.csv`):**  
  `f88dbe231d7c626d9d39162048aa610de4282caacf4e1ad403771e439d362afb`
- Stage 1–3 findings apply strictly to the five-subject supervised calibration subset. Phase 4 benchmarks (`M4`, `M6`, `M7`, `M8`, `M9`) evaluate cross-subject generalization, classical feature/window ablations, and few-shot calibration across **40 NinaPro DB2 subjects** (tested on 8 outer subjects: `S1, S6, S11, S16, S21, S26, S31, S36`). Original dataset redistribution remains subject to NinaPro DB2's terms.

---

## 3. Methodology

### 3.1 Signal Processing & Normalization

- 4th-order zero-phase Butterworth bandpass filter (`20–450 Hz`) applied to 12-channel sEMG.
- **Stage 2 Calibration Split (`3 + 1 + 1`):** For each test subject `S_t`, 1 separate validation subject `S_v` is used exclusively for tuning/early stopping, and the remaining 3 subjects form the training set.
- **Train-only Z-score normalization (Stage 2):** Mean and standard deviation are fit strictly on the 3 training subjects and reused unchanged across `S_v`, `S_t`, and all `k ∈ {0, 1, 2, 3}`.
- **Phase 4 40-Subject Cross-Subject Split (`39 + 1`):** Each outer test subject (`S1, S6, S11, S16, S21, S26, S31, S36`) is pretrained on the other 39 subjects, fine-tuned on calibration repetitions `{1, 2}` (when applicable), and evaluated on held-out repetitions `{3, 4, 5, 6}` using per-subject Z-score normalization.

### 3.2 Models Benchmarked

- **Random Forest (`RMS + MAV` & `Hudgins_TD`, 200 trees)**
- **Linear Discriminant Analysis (`LDA`, `RMS + MAV` & `Hudgins_TD`)**
- **`TinyMyoNet` (PyTorch):** Lightweight `Conv1d` patch embedding + 2-layer Transformer Encoder (Stage 2 head-only fine-tuning).
- **`M6` & `M7` — 1D-CNN (PyTorch, 40 subjects):** Multi-layer `nn.Conv1d` evaluated zero-shot (`M6`) and with 2-trial subject calibration fine-tuning (`M7`).
- **`M9` — Hybrid 1D-CNN + Transformer Encoder (PyTorch, 40 subjects):** 2-stage `Conv1d` feature extractor feeding a 2-layer `TransformerEncoder` (`d_model=128`, `nhead=4`), evaluated with 2-trial subject calibration at the window level.

---

## 4. Phase 4 Results: 40-Subject Benchmarks (`M4`, `M6`, `M7`, `M8`, `M9`)

Evaluated across **8 held-out outer test subjects** (`S1`, `S6`, `S11`, `S16`, `S21`, `S26`, `S31`, `S36`) using 12-channel, 2,000 Hz sEMG filtered at `20–450 Hz` and `200 ms` sliding windows (`50%` overlap, except where window size is ablated in `M4`):

### M6 vs M7 vs M9 Summary

| Model | Regime | Macro-F1 (Mean ± Std) | Delta vs M7 |
| :--- | :--- | :---: | :---: |
| **M6: 1D-CNN** | Zero-shot | 0.4589 ± 0.1306 | -0.4275 |
| **M7: 1D-CNN** | 2-trial calibration | **0.8864 ± 0.0596** | **0.0000** |
| **M9: Hybrid CNN-Transformer** | 2-trial calibration (window-level) | 0.6172 ± 0.0734 | -0.2692 |

![M6 vs M7 vs M9 Benchmark Comparison](results/m9_cnn_transformer/m7_vs_m9_comparison.png)

### M4 Classical Feature & Window-Size Ablation (8 Outer Subjects, 2-Trial Calib)

Evaluated on the same 8 outer test subjects (`S1, S6, S11, S16, S21, S26, S31, S36`), 2 calibration repetitions (`{1, 2}`), and held-out repetitions (`{3, 4, 5, 6}`):

| Model | Feature Set | Window (ms) | Macro-F1 (Mean ± Std) |
| :--- | :--- | :---: | :---: |
| **Random Forest** | **Hudgins_TD** | **400** | **0.6297 ± 0.0723** |
| Random Forest | Hudgins_TD | 200 | 0.6160 ± 0.0737 |
| Random Forest | RMS+MAV | 400 | 0.6052 ± 0.0767 |
| LDA | Hudgins_TD | 400 | 0.6037 ± 0.0991 |
| Random Forest | Hudgins_TD | 100 | 0.5888 ± 0.0727 |
| Random Forest | RMS+MAV | 200 | 0.5880 ± 0.0693 |
| Random Forest | RMS+MAV | 100 | 0.5688 ± 0.0742 |
| LDA | Hudgins_TD | 200 | 0.5593 ± 0.0836 |
| LDA | RMS+MAV | 400 | 0.5434 ± 0.0751 |
| LDA | Hudgins_TD | 100 | 0.5178 ± 0.0760 |
| LDA | RMS+MAV | 200 | 0.4997 ± 0.0699 |
| LDA | RMS+MAV | 100 | 0.4666 ± 0.0663 |

![M4 Feature and Window-Size Ablation](results/m4_feature_window_ablation/m4_ablation_plot.png)

### M9 Per-Subject Breakdown (`2_trial_calib`, Window-Level)

| Subject | Macro-F1 | Window Acc | Balanced Acc | Elapsed (s) |
| :--- | :---: | :---: | :---: | :---: |
| S1 | 0.739 | 0.747 | 0.740 | 454.5 |
| S6 | 0.704 | 0.673 | 0.716 | 453.0 |
| S11 | 0.576 | 0.586 | 0.587 | 449.2 |
| S16 | 0.631 | 0.623 | 0.637 | 447.0 |
| S21 | 0.539 | 0.519 | 0.553 | 445.4 |
| S26 | 0.578 | 0.587 | 0.591 | 444.8 |
| S31 | 0.542 | 0.534 | 0.552 | 445.0 |
| S36 | 0.628 | 0.628 | 0.630 | 446.3 |

### M8 Statistical Validation Summary (8 Outer Test Subjects, $\alpha = 0.05$)

#### 95% Confidence Intervals (Macro-F1, $n = 8$, Student-$t$)

| Model | Regime | Mean ± Std | 95% CI |
| :--- | :--- | :---: | :---: |
| **M6: 1D-CNN** | Zero-shot | 0.4589 ± 0.1306 | [0.3497, 0.5681] |
| **M7: 1D-CNN** | 2-trial calibration | **0.8864 ± 0.0596** | **[0.8366, 0.9362]** |
| **M9: Hybrid CNN-Transformer** | 2-trial calib (window-level) | 0.6172 ± 0.0734 | [0.5559, 0.6785] |

#### Hypothesis Tests (M9 Per-Subject Scores vs. Benchmark Means)

| Comparison | Delta (M9 − Ref) | Wilcoxon $W$ | Wilcoxon $p$-value | $t$-test $p$-value | Significant ($p < 0.05$)? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **M9 vs M7 (0.8864)** | -0.2692 | 0.0 | 0.0078 | 1.6746e-05 | Yes |
| **M9 vs M6 (0.4589)** | +0.1583 | 0.0 | 0.0078 | 4.8988e-04 | Yes |

*(Note: Per-subject tests compare M9's 8 outer-subject scores against the published M6/M7 8-subject means; replace with exact paired scores if per-subject M6/M7 CSVs are added later.)*

**Key Phase 4 Findings:**

- **Few-shot calibration is essential:** Adapting the 1D-CNN with just 2 calibration trials per gesture (`M7`) boosts Macro-F1 from **`0.4589`** (`M6` zero-shot) to **`0.8864`** (**`+42.75 pp`**).
- **Window length & feature richness matter for classical baselines (`M4`):** Longer windows (`100 ms → 200 ms → 400 ms`) and richer time-domain features (`Hudgins_TD` vs. `RMS+MAV`) monotonically improve Macro-F1 for both Random Forest and LDA, peaking at **`0.6297 ± 0.0723`** (`RF + Hudgins_TD @ 400 ms`). Even the strongest classical baseline trails calibrated `M7` (`0.8864`) by **`25.67 pp`**.
- **Pure 1D-CNN outperforms the Hybrid CNN-Transformer in low-data sEMG:** `M9` (`0.6172 ± 0.0734`) beat zero-shot `M6` (`+15.83 pp`, $p = 0.0078$) and matched `RF + Hudgins_TD @ 200 ms` (`0.6160`), but trailed `M7` (`-26.92 pp`, $p = 0.0078$) across every outer test subject. In this ablation, adding a 2-layer Transformer Encoder without positional embeddings or trial-level majority voting introduced extra capacity that overfit during 2-trial fine-tuning.

---

## 5. Stage 2 Results: 3+1+1 User Calibration (`k = 0..3`, 5-Subject Subset)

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

**Key Finding:** With only `1–3` calibration repetitions per movement on 12-channel forearm sEMG, a simple **Random Forest on RMS+MAV features** outperformed a head-only fine-tuned Transformer by **`+26.5 pp at k = 3`** (`91.64%` vs. `65.10%`). Every subject improved monotonically with calibration.

---

## 6. Stage 3: Single-Trial sEMG Inspector Demo

A lightweight local **Streamlit** app (`app/single_trial_inspector.py`) lets you pick any held-out trial from repetitions `{4, 5, 6}` of `S1–S5` and inspect the filtered 12-channel waveform, canonical movement label (`config/ninapro_db2_e1_labels.py`), leak-free split confirmation, Random Forest (`k=3`) verdict, and top-5 class probabilities.

![Stage 3 Inspector Controls and Verdict](results/stage3_demo/single_trial_inspector_S1_M1_rep4_1.png)

![Stage 3 Inspector 12-Channel Waveform and Top-5 Probabilities](results/stage3_demo/single_trial_inspector_S1_M1_rep4_2.png)

---

## 7. Prior Audits & Honest Negative Results

### 7.1 Phase 1 & Phase 2 — Zero-Shot Nested LOSO (`510` Trials, `k = 0`)

- **Phase 1 Random Forest (`RMS+MAV`, LOSO):** `28.63%` mean accuracy (`21.13%` macro-F1; automated manifest reference `29.02%`).
- **Phase 2a `TinyMyo` (no warmup):** `29.80%` trial accuracy (`[26.00%, 33.91%]` Wilson 95% CI, `26.38%` macro-F1, shuffle control `9.02%` PASSED vs. `5.88%` chance).
- **Phase 2b `TinyMyo` (5-epoch warmup):** `28.24%` trial accuracy (`[24.50%, 32.29%]`, `23.65%` macro-F1, shuffle control `7.06%` PASSED).

![Confusion Matrix](results/plots/confusion_matrix_audited.png)

### 7.2 What Did *Not* Work (Documented Honestly)

1. **Raw-waveform Masked Autoencoding (MAE) plateaued:** Reconstruction loss stalled quickly (`masked_MSE`: `1.014 → 0.988`), so `full_ft` (`27.45%`) did not beat `scratch` (`28.24%`) and `linear_probe` dropped to `21.76%` (though it recovered small non-zero recall on `M3`, `M5`, `M8`).
2. **Severe zero-shot class collapse:** With only 3 training subjects per fold, `M2–M5` collapsed to `0%` recall and `M9` absorbed `40.0%` of `M10` and `M11`.
3. **INT8 CPU Quantization tradeoff:** Dynamic INT8 quantization reduced model size (`0.376 MB → 0.280 MB`) but *increased* CPU latency (`0.886 ms → 1.705 ms`) on this small Transformer.
4. **M9 Hybrid CNN-Transformer window-level gap:** Adding a 2-layer Transformer Encoder without positional embeddings or trial-level majority voting trailed the calibrated 1D-CNN (`M7`) by `-26.92 pp` (`0.6172` vs. `0.8864` Macro-F1, Wilcoxon $p = 0.0078$).
5. **OpenSim `Arm26` scope mismatch (archived):** The `Arm26` model only exposes shoulder/elbow coordinates (`r_shoulder_elev`, `r_elbow_flex`), not finger/wrist DOFs. The cosine-ramped `.mot` exports (`M13`, `M14`, `M17`) and `M17 → M12` error study are retained strictly as archived kinematic smoke-test assets in `archive/opensim_arm26/opensim_mot_audited/`.

---

## 8. Reproduction Commands

```powershell
# Phase 4: M6 vs M7 vs M9 Benchmark Comparison Chart & Markdown Table
python src/05_phase4_eval/compare_m7_m9.py

# Phase 4 (M8): Statistical Validation (Wilcoxon & 95% CIs)
python src/05_phase4_eval/run_m8_stats.py

# Stage 2: 3+1+1 Calibration Experiment (Colab T4 GPU recommended, ~8–15 min)
python src/04_tinymyo/eval_calibration_3plus1.py

# Stage 3: Launch Local Single-Trial sEMG Inspector
streamlit run app/single_trial_inspector.py

# Prior Phase 2 Audits
python src/04_tinymyo/eval_trial_level_loso.py
python src/04_tinymyo/analyze_trial_errors.py
```

---

## 9. Research Gap Analysis & Phase 4 Roadmap

**Proposed Title:** *"Cross-Subject Surface Electromyography-Based Hand Movement Recognition: Subject Diversity, Representation Learning, and Few-Shot Calibration"*

### Track A — Active Research Focus

Core questions: **(RQ1)** How does training-subject diversity (`5 → 10 → 20 → 39` subjects) affect subject-independent performance? **(RQ2)** Can deep learning/self-supervised representations beat classical feature engineering? **(RQ3)** How much does `k = 1..3` subject-specific calibration help across all 40 subjects? *(Primary metric locked before experiments: **Macro-F1**.)*

| Milestone / Gap | Focus | Priority | Status |
| --- | --- | --- | --- |
| **M1 (`TASK-P4-001`)** | Phase 2 baseline audit, reconcile Phase 1 discrepancy (`28.63%` vs. `29.02%`), freeze configs (`research/configurations/*.yaml`) | Critical | Complete |
| **M2 (`GAP-001`)** | Expand from 5 subjects to all **40 NinaPro DB2 subjects** (`EXP-001..004` scaling curve) | Critical | Complete |
| **M3–M4 (`GAP-002`, `GAP-003`)** | Feature ablations (`RMS+MAV`, `Hudgins_TD`) & window ablations (`100–400 ms`) | High | Complete |
| **M5–M7 (`GAP-004`)** | 40-subject calibration expansion (`M6` zero-shot, `M7` 1D-CNN 2-trial calib, `M9` CNN-Transformer ablation) | Very High | Complete |
| **M8** | Statistical validation (Wilcoxon signed-rank, 95% CIs) & final research write-up | Critical | Complete |

---

## 10. Implementation Status

| Component | Status |
| --- | --- |
| Dataset inspection, `20–450 Hz` filtering & SHA-256 boundaries | Complete |
| Phase 1 & Phase 2 Nested LOSO + Shuffle Negative Controls | Complete |
| Stage 2 `3+1+1` Calibration (`k=0..3`, RF/TinyMyo/LDA, 3 seeds) | Complete |
| Stage 3 Streamlit Single-Trial Inspector (`app/single_trial_inspector.py`) | Complete |
| **Phase 4 (`M4`):** Classical feature (`RMS+MAV`, `Hudgins_TD`) & window (`100–400 ms`) ablation | Complete |
| **Phase 4 (`M6`, `M7`, `M9`):** 40-subject deep learning & Transformer ablation | Complete |
| **Phase 4 (`M8`):** Statistical significance tests & final research write-up | Complete |
| Archived OpenSim 4.6 `Arm26` `.mot` smoke-test assets | Archived |

---

## Researcher

**Akash Madhavan**

B.Tech – Artificial Intelligence and Data Science (AI & DS)

Diploma – Computer Engineering

*Research interests: Applied AI/ML, Biomedical Signal Processing, Surface Electromyography (sEMG), Human Movement Recognition, Musculoskeletal Simulation (OpenSim).*

*Disclaimer: This project is strictly for research and educational purposes. It is not a clinically validated system and must not be used for medical diagnosis, treatment decisions, or patient care.*