# EMG-Based Hand Movement Recognition and OpenSim Analysis

**Researcher:** Akash Madhavan **Project Status:** Audited End-to-End Prototype (MyoAudit Phase 2 Complete) **Repository Visibility:** Public

[Live Project Page](https://akashmadhavan-ai.github.io/EMG-Based-Hand-Movement-Recognition-and-OpenSim/) • [Source Code](https://github.com/akashmadhavan-ai/EMG-Based-Hand-Movement-Recognition-and-OpenSim)

---

## 1. Project Overview

This research project analyses surface Electromyography (sEMG) signals, recognizes hand and arm movements using machine learning and deep learning, and visualizes musculoskeletal kinematics using **OpenSim 4.6 (`Arm26`)**.

Using a five-subject subset of **NinaPro **DB2\***\*, the pipeline covers signal filtering, trial segmentation, feature extraction, statistical analysis, **zero-leakage Nested Leave-One-Subject-Out (**LOSO**)** evaluation with a `TinyMyo`-inspired Transformer (`PyTorch`), channel-shuffle negative controls, **SHA**-**256\*\* dataset provenance manifests, and automated export of smooth `.mot` trajectories into OpenSim `Arm26`.

---

## 2. Research Objectives

- Process and analyse surface **EMG** signals using zero-phase Butterworth bandpass filtering.
- Investigate **EMG** signal characteristics and variability across multiple subjects.
- Extract trial-level features (**RMS**, **MAV**) and sliding-window representations.
- Study hand movement patterns using statistical analysis and significance testing.
- Develop and benchmark baseline ML and deep learning (`TinyMyo`) models for movement classification.
- Enforce **zero-leakage Nested **LOSO\*\*\*\* evaluation with inner-validation early stopping and negative controls.
- Diagnose cross-subject failure modes via per-trial confusion matrix and error analysis.
- Visualize audited movement classes in **OpenSim 4.6 (`Arm26`)** via smooth, cosine-ramped `.mot` files.

---

## 3. Dataset

**Dataset:** NinaPro **DB2** **Official dataset documentation:** [https://ninapro.hevs.ch/instructions/**DB2**.html](https://ninapro.hevs.ch/instructions/**DB2**.html)

### Current experimental subset

| Parameter                                        | Configuration |
| :----------------------------------------------- | ------------: |
| Subjects                                         |   5 (`S1–S5`) |
| EMG channels                                     |            12 |
| Movement labels                                  | 17 (`M1–M17`) |
| Repetitions per movement                         |             6 |
| Sampling frequency                               |       2000 Hz |
| Total trials                                     |           510 |
| Sliding windows (`400` samples, `STEP_SIZE=100`) |        41,927 |

- **Boundaries provenance **SHA**-**256** (`results/**CSV**/multisubject_trial_boundaries.csv`):**  
  `f88dbe231d7c626d9d39162048aa610de4282caacf4e1ad403771e439d362afb`

The full NinaPro **DB2** dataset contains additional subjects and movement recordings; findings here apply strictly to this five-subject subset. Original dataset redistribution and publication of derived data remain subject to NinaPro **DB2**'s terms.

---

## 4. Research Methodology

### 4.1 EMG Data Inspection & Signal Processing

- Inspect dataset structure, channels, movement labels, stimulus markers, and repetition boundaries.
- Apply 4th-order Butterworth bandpass filtering (`20–**450** Hz`) and extract validated trial segments.
- Apply **per-subject Z-score normalization** to prevent cross-subject leakage.

### 4.2 Feature Extraction & Statistical Analysis

- **Trial-level features:** Root Mean Square (`**RMS**`) and Mean Absolute Value (`**MAV**`) across 12 channels.
- **Statistical analysis:** Cross-subject comparisons, movement-wise profiles, ranking agreement, and Friedman significance testing.

### 4.3 Machine Learning & Audited Deep Learning (Nested LOSO)

- **Baseline ML:** Trial-level **LOSO** across `Dummy`, `Logistic Regression`, `**KNN**`, `**SVM** (**RBF**)`, and `Random Forest`.
- **Deep Learning (`src/04_tinymyo/eval_trial_level_loso.py`):**
  - **Strict zero-leakage Nested **LOSO**:** One subject held out for testing (`**TEST**`), one separate subject used exclusively for early stopping (`INNER_VAL`), and the remaining three subjects used for training (`**TRAIN**`).
  - **Trial-level majority voting** across sliding windows (`(12, **400**)` with `STEP_SIZE=**100**`).
  - **Channel-shuffle negative control** (`**PASSED**` when shuffled accuracy drops well below true accuracy and near `5.88%` chance).
  - **Automated provenance:** Outputs **SHA**-**256** `result_manifest.json`, per-subject summary **CSV**, and \***\*510** per-trial `(y_true, y_pred)` predictions\*\*.

### 4.4 Error Analysis (`src/04_tinymyo/analyze_trial_errors.py`)

- Row-normalized `17×17` confusion matrix heatmap across all **510** audited trials.
- Extraction of top confused `(y_true → y_pred)` pairs and focused breakdowns of OpenSim (`**M13**`, `**M14**`, `**M17**`) and hard (`M3`, `M4`, `M5`, `M8`) classes.

### 4.5 OpenSim 4.6 Integration (`src/05_opensim/export_mot_files.py`)

- Reads the audited `result_manifest.json` directly and links exported `.mot` files via `opensim_export_manifest.json`.
- Generates `3.00 s` (`**100** Hz`, `**301**` rows) smooth cosine-ramped trajectories for `r_shoulder_elev` and `r_elbow_flex` to eliminate step-function discontinuities in OpenSim 4.6 (`Arm26`).

---

## 5. Technologies and Tools

| Technology                  | Application                                                    |
| :-------------------------- | :------------------------------------------------------------- |
| Python                      | Research implementation                                        |
| NumPy / Pandas              | Numerical computation and dataset processing                   |
| SciPy / Statsmodels         | Signal processing and statistical analysis                     |
| Scikit-learn                | Baseline ML models and evaluation metrics                      |
| **PyTorch (CUDA / T4 GPU)** | **`TinyMyo` Transformer training and Nested LOSO evaluation**  |
| Matplotlib                  | Confusion matrices and diagnostic plots                        |
| **OpenSim 4.6**             | **Musculoskeletal `Arm26` simulation and `.mot` verification** |
| Google Colab & Drive        | GPU execution and persistent manifest backup                   |
| Git and GitHub              | Version control                                                |

### Planned Technologies

- React, FastAPI, Three.js (for an interactive research platform; not yet implemented)

---

## 6. Machine Learning Models

### Implemented Baseline Models

## Dummy Classifier ## Logistic Regression ## K-Nearest Neighbors (KNN) ## Support Vector Machine (SVM with RBF kernel) ## Random Forest (`RMS only`, `MAV only`, `RMS + MAV`)

### Implemented Deep Learning Model

- **`TinyMyoNet` (PyTorch):** Lightweight `Conv1d` patch embedding + 2-layer Transformer Encoder trained with AdamW and Cross-Entropy loss under strict Nested **LOSO**.

### Planned Extensions

- Pretrained foundation-model comparison (`--mode scratch | linear_probe | full_ft`)
- **CNN**-**LSTM**, **TCN**, and **GNN** architectures

---

## 7. Audited Evaluation Results

### 7.1 Phase 1 — Random Forest Baseline (5-Subject LOSO)

| Feature set                 | Model             | Mean Accuracy | Mean Macro-F1 |
| :-------------------------- | :---------------- | ------------: | ------------: |
| RMS only (12 features)      | Random Forest     |        28.04% |        19.95% |
| MAV only (12 features)      | Random Forest     |        27.45% |        21.32% |
| **RMS + MAV (24 features)** | **Random Forest** |    **28.63%** |    **21.13%** |

_(Phase 1 reference trial accuracy used in automated manifest delta: `29.02%`.)_

### 7.2 Phase 2 — Audited `TinyMyo` Nested LOSO (`S1–S5`, `41,927` windows)

| Experiment                             | Trial Accuracy |   Wilson 95% CI    |  Macro-F1  | Shuffle Control (chance = 5.88%) | Key Finding                                                                                                                                |
| :------------------------------------- | :------------: | :----------------: | :--------: | :------------------------------: | :----------------------------------------------------------------------------------------------------------------------------------------- |
| **Phase 2a: TinyMyo (no warmup)**      |   **29.80%**   | `[26.00%, 33.91%]` | **26.38%** |         `9.02%` (PASSED)         | `+0.78 pp` vs. Phase 1 (`29.02%`); `S1`/`S2` halted at ep 2                                                                                |
| **Phase 2b: TinyMyo (5-epoch warmup)** |     28.24%     | `[24.50%, 32.29%]` |   23.65%   |         `7.06%` (PASSED)         | Saved **510 per-trial `(y_true, y_pred)` rows**; improved `S3` (`18.63% → 20.59%`), mild overfitting on `S1`/`S4` with 3 training subjects |

#### Per-Subject Breakdown (Phase 2a — No Warmup)

| Test Subject | Inner Val | Best Epoch | Window Acc | Trial Acc | Trial Macro-F1 | Shuffle Control |
| :----------: | :-------: | :--------: | :--------: | :-------: | :------------: | :-------------: |
|      S1      |    S2     |     2      |   23.68%   |  34.31%   |     27.22%     |      9.80%      |
|      S2      |    S1     |     2      |   22.21%   |  32.35%   |     24.46%     |     11.76%      |
|      S3      |    S1     |     5      |   17.42%   |  18.63%   |     15.01%     |      9.80%      |
|      S4      |    S1     |     4      |   17.73%   |  34.31%   |     31.71%     |      8.82%      |
|      S5      |    S1     |     15     |   23.40%   |  29.41%   |     21.18%     |      4.90%      |

### 7.3 Error Analysis (510 Audited Trials — Phase 2b)

![Confusion Matrix](results/plots/confusion_matrix_audited.png)

Errors follow structured anatomical confusion patterns rather than random noise:

1. **Class-sink collapse onto `M9`:** `M9` achieves **93% recall** (`28/30`) but **39% precision**, absorbing `40.0%` of `**M10**` (`12/30`), `40.0%` of `**M11**` (`12/30`), and `6/30` of `M5`.
2. **Low-amplitude / fine-finger collapse (`0%` recall):** `M2`, `M3`, `M4`, and `M5` collapse completely across unseen subjects with only 3 training subjects per fold and from-scratch weights.
3. **Symmetric forearm synergy confusion:** `M8 ↔ **M15**` / `M7` confuse symmetrically (`M8 → M7`: 7, `M8 → **M15**`: 7; `**M15** → M8`: 7, `**M15** → M7`: 7).
4. **Top confused pairs (`y_true → y_pred`):** `**M10** → M9` (40.0%), `**M11** → M9` (40.0%), `**M12** → **M16**` (33.3%), `**M12** → **M17**` (30.0%), `M2 → **M15**` (30.0%), `**M17** → **M12**` (26.7%).

Full table: `results/**CSV**/top_confused_pairs.csv`

## Pretrained vs. Scratch Ablation (Nested LOSO, 510 Trials)

| Mode                            |   Trial Acc (Wilson 95% CI)   |  Macro-F1  | vs. Phase 1 RF (`29.02%`) |    `M3`    |  `M4`  |    `M5`    |    `M8`    | Shuffle Control |
| :------------------------------ | :---------------------------: | :--------: | :-----------------------: | :--------: | :----: | :--------: | :--------: | :-------------: |
| **`scratch`** (baseline)        | **28.24%** `[24.50%, 32.29%]` | **23.65%** |        `-0.78 pp`         |   `0.00`   | `0.00` |   `0.00`   |   `0.10`   | `7.06%` (PASS)  |
| **`linear_probe`** (frozen MAE) |  `21.76%` `[18.40%, 25.55%]`  |  `17.61%`  |        `-7.26 pp`         | **`0.10`** | `0.00` | **`0.03`** | **`0.23`** | `8.43%` (PASS)  |
| **`full_ft`** (MAE + diff. LR)  |  `27.45%` `[23.76%, 31.48%]`  |  `23.59%`  |        `-1.57 pp`         |   `0.03`   | `0.00` |   `0.00`   |   `0.10`   | `6.67%` (PASS)  |

_Note: Masked Autoencoding (MAE) pretraining on raw Z-scored 12-channel waveforms plateaued quickly (`masked_MSE`: `1.014 → 0.988`), explaining why `full_ft` matched `scratch` without surpassing it. However, `linear_probe` recovered non-zero recall on hard classes `M3`, `M5`, and `M8`._

---

## 8. OpenSim 4.6 Musculoskeletal Analysis (`Arm26`)

**Model:** `Arm26` (`BIClong`, `BICshort`, `TRIlong`, `TRIlat`, `TRImed`, `BRA`)

Three elbow/shoulder classes are exported from the audited manifest into smooth, cosine-ramped `.mot` trajectories (`3.00 s` duration, `100 Hz`, `301` rows, peak at `t = 1.50 s`) linked via `results/opensim_mot_audited/opensim_export_manifest.json`:

| Movement                         |  Audited Recall (Phase 2b)   | `r_shoulder_elev` |  `r_elbow_flex`   | Motion File                                  |
| :------------------------------- | :--------------------------: | :---------------: | :---------------: | :------------------------------------------- |
| **`M13`** (elbow flexion)        | `53.3%` (`16/30`, F1 `0.59`) | `0° → 15.0° → 0°` | `0° → 90.0° → 0°` | `arm26_M13_elbow_flexion_audited.mot`        |
| **`M14`** (elbow pronation/flex) | `60.0%` (`18/30`, F1 `0.49`) | `0° → 20.0° → 0°` | `0° → 75.0° → 0°` | `arm26_M14_elbow_pronation_flex_audited.mot` |
| **`M17`** (elbow extension hold) | `46.7%` (`14/30`, F1 `0.44`) | `0° → 10.0° → 0°` | `0° → 45.0° → 0°` | `arm26_M17_elbow_extension_hold_audited.mot` |

_(Primary `M17` error mode: misclassified as `M12` in `8/30` trials and `M16` in `5/30` trials.)_

| Movement                         |                                  Joint Plot                                   |                                      Arm26 Animation                                      |
| :------------------------------- | :---------------------------------------------------------------------------: | :---------------------------------------------------------------------------------------: |
| **`M13`** (elbow flexion)        |    ![M13 Plot](results/opensim_mot_audited/M13_elbow_flexion_audited.png)     |    [Watch M13 Video](results/opensim_mot_audited/arm26_M13_elbow_flexion_audited.mp4)     |
| **`M14`** (elbow pronation/flex) | ![M14 Plot](results/opensim_mot_audited/M14_elbow_pronation_flex_audited.png) | [Watch M14 Video](results/opensim_mot_audited/arm26_M14_elbow_pronation_flex_audited.mp4) |
| **`M17`** (elbow extension hold) | ![M17 Plot](results/opensim_mot_audited/M17_elbow_extension_hold_audited.png) | [Watch M17 Video](results/opensim_mot_audited/arm26_M17_elbow_extension_hold_audited.mp4) |

Simulation outputs are model-based kinematic estimates and should not be interpreted as direct biological force measurements.

### Error-to-Kinematics Case Study (`M17` → `M12`)

To quantify the physical impact of the primary `M17` misclassification mode (`8/30` trials predicted as `M12`), a representative error pair is exported to `Arm26` `.mot` trajectories (`src/05_opensim/compare_true_vs_pred_opensim.py`):

| Joint Coordinate  |   MAE   |   RMSE   | Peak Error |
| :---------------- | :-----: | :------: | :--------: |
| `r_shoulder_elev` | `2.49°` | `3.06°`  |  `5.00°`   |
| `r_elbow_flex`    | `9.97°` | `12.23°` |  `20.00°`  |

![True M17 vs Predicted M12 Arm26 Comparison](results/opensim_mot_audited/M17_vs_M12_true_vs_pred_comparison.png)

---

## 9. Current Project Implementation Status

| Research component                                            | Status      |
| :------------------------------------------------------------ | :---------- |
| Dataset inspection & filtering                                | Implemented |
| Trial segmentation & boundaries SHA-256                       | Implemented |
| RMS / MAV extraction & statistical analysis                   | Implemented |
| Trial-level baseline ML (LOSO)                                | Implemented |
| Window-level `TinyMyo` (PyTorch, Nested LOSO)                 | Implemented |
| Negative shuffle control & `result_manifest.json`             | Implemented |
| 510-trial confusion matrix & error analysis                   | Implemented |
| OpenSim 4.6 `Arm26` `.mot` export & verification              | Implemented |
| Pretrained vs. scratch benchmark (`linear_probe` / `full_ft`) | Planned     |
| Per-trial true vs. predicted OpenSim comparison               | Planned     |
| Interactive web platform (React / FastAPI / Three.js)         | Planned     |

---

## 10. Reproduction Commands

```
# 1. Run audited Nested LOSO evaluation (T4 GPU recommended, ~2.3 min)
python src/04_tinymyo/eval_trial_level_loso.py

# 2. Generate 17x17 confusion matrix and top confused pairs CSV
python src/04_tinymyo/analyze_trial_errors.py

# 3. Export audited OpenSim 4.6 Arm26 .mot trajectories

python src/05_opensim/export_mot_files.py '''

```

---

### Research Limitations

Experiments currently use a five-subject subset (S1–S5) from NinaPro **DB2**.

With only 3 training subjects per Nested **LOSO** fold, cross-subject generalization remains limited—particularly for fine-finger classes (M2–M5).

Models are currently trained from scratch; pretrained sEMG foundation models have not yet been benchmarked.

OpenSim outputs represent canonical model-based kinematics driven by audited classifications rather than direct biological force measurements.

This repository is a research prototype, not a clinically validated medical device.

## Future Research Work

Add --mode scratch | linear_probe | full_ft to compare from-scratch vs. pretrained sEMG foundation models.

Export matched per-trial true vs. predicted .mot comparisons for misclassified **M17** trials in OpenSim.

Expand evaluation beyond five subjects to test whether M2–M5 and M9 collapse recover with more training subjects.

Develop a decoupled interactive web platform (React / Three.js frontend, FastAPI backend) for sEMG inspection and musculoskeletal visualization.

## Researcher

### Akash Madhavan

B.Tech – Artificial Intelligence and Data Science (AI & DS)

Diploma – Computer Engineering

### Research Interests

Artificial Intelligence and Machine Learning

### Biomedical Signal Processing

Surface Electromyography (sEMG)

### Human Movement Recognition

Musculoskeletal Simulation (OpenSim)

### Healthcare Technology

Disclaimer: This project is intended strictly for research and educational purposes. It is not a clinically validated system and must not be used for medical diagnosis, treatment decisions, or patient care.
