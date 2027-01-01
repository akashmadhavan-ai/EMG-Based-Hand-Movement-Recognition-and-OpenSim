# EMG-Based Hand Movement Recognition and OpenSim Analysis
 
**Researcher:** Akash Madhavan  
**Status:** Phase 4 Complete: 40-Subject NinaPro DB2 Study  
**Repository:** Public
 
<p align="center">
  <a href="https://akashmadhavan-ai.github.io/EMG-Based-Hand-Movement-Recognition-and-OpenSim/">Live Project Page</a> ·
  <a href="https://github.com/akashmadhavan-ai/EMG-Based-Hand-Movement-Recognition-and-OpenSim">Source Code</a> ·
  <a href="https://www.kaggle.com/code/akashmadhavan3718/myoaudit-1">Kaggle Notebook (myoaudit-1)</a>
</p>
 
<p align="center">
  <img src="https://img.shields.io/badge/Research-Completed-brightgreen" alt="Research status">
  <img src="https://img.shields.io/badge/Dataset-NinaPro%20DB2-blue" alt="Dataset">
  <img src="https://img.shields.io/badge/Subjects-40-orange" alt="Subjects">
  <img src="https://img.shields.io/badge/Framework-PyTorch-red" alt="PyTorch">
  <img src="https://img.shields.io/badge/OpenSim-4.6-00599C" alt="OpenSim 4.6">
  <img src="https://img.shields.io/badge/License-MIT-lightgrey" alt="MIT License">
</p>
 
---
 
## 1. Project Overview
 
This research investigates **surface Electromyography (sEMG) hand movement recognition** on NinaPro DB2 (Exercise 1), with musculoskeletal visualization in OpenSim 4.6. It asks two practical questions:
 
- **Calibration impact:** How much do one to three repetitions of user-specific data improve recognition for a new subject?
- **Architecture trade-offs:** How do classical methods (Random Forest, LDA) compare with deep models (TinyMyo, 1D-CNN, Hybrid CNN-Transformer)?
 
The 40-subject dataset is used for training, and Phase 4 models are tested on **8 held-out outer subjects**.
 
**Headline result:** with 2-repetition calibration, the 1D-CNN (M7) reaches **0.8779 trial-level Macro-F1** (0.6412 window-level), compared with 0.3259 zero-shot.
 
| Component | Description |
| --- | --- |
| Dataset | NinaPro DB2, Exercise 1 (`S1–S40`, 17 gestures) |
| Signal processing | 12-channel sEMG, 20–450 Hz zero-phase Butterworth filter |
| Classical models | Random Forest and LDA (`RMS+MAV`, `Hudgins_TD`) |
| Deep learning | TinyMyo-inspired Transformer, 1D-CNN (`M6`/`M7`), Hybrid CNN-Transformer (`M9`) |
| Demo | Streamlit Single-Trial Inspector |
| Kinematics | OpenSim 4.6 `wrist.osim` playback and archived `Arm26` assets |
| Provenance | SHA-256 trial-boundary manifest |
 
---
 
## 2. OpenSim 4.6 Playback
 
Predicted class probabilities are mapped to joint trajectories and rendered in OpenSim 4.6.
 
<p align="center">
  <img src="results/opensim/S1_trial_1_playback.gif" width="88%" alt="OpenSim 4.6 S1_trial_1 wrist playback">
  <br><sub><code>S1_trial_1</code> playback (84 frames, 7.00 s)</sub>
</p>
 
---
 
## 3. Research Pipeline
 
```mermaid
flowchart TD
    A["NinaPro DB2 Exercise 1"] --> B["Dataset inspection"]
    B --> C["Trial boundaries + SHA-256"]
    C --> D["20–450 Hz Butterworth filtering"]
    D --> E["Feature extraction"]
    D --> F["Raw windows"]
    E --> G["Random Forest / LDA"]
    F --> H["TinyMyo / 1D-CNN / CNN-Transformer"]
    G --> I["Calibration and evaluation"]
    H --> I
    I --> J["Statistical validation (M8)"]
    I --> K["Streamlit inspector"]
    I --> L["OpenSim playback"]
```
 
---
 
## 4. Dataset and Provenance
 
**Dataset:** NinaPro DB2, Exercise 1 ([official documentation](https://ninapro.hevs.ch/instructions/DB2.html))
 
| Parameter | Stages 1–3 | Phase 4 |
| --- | --- | --- |
| Subjects | 5 (`S1–S5`) | 40 (`S1–S40`) |
| EMG channels | 12 | 12 |
| Movement labels | 17 (`M1–M17`) | 17 (`M1–M17`) |
| Repetitions per movement | 6 | 6 |
| Sampling frequency | 2,000 Hz | 2,000 Hz |
| Total trials | 510 | 4,080 |
| Window | 400 samples, step 100 | 200 ms, 50% overlap |
 
- **5-subject boundary manifest:** `results/CSV/multisubject_trial_boundaries.csv`
- **SHA-256:** `f88dbe231d7c626d9d39162048aa610de4282caacf4e1ad403771e439d362afb`
- **40-subject boundaries:** `data/processed_40subj/ninapro_db2_e1_40subj_boundaries.csv`
- **Outer test subjects:** `S1, S6, S11, S16, S21, S26, S31, S36`
 
Dataset redistribution is subject to NinaPro DB2's terms.
 
---
 
## 5. Methodology
 
- **Filtering:** 4th-order zero-phase Butterworth bandpass (20–450 Hz).
- **Stage 2 (`3+1+1`):** 3 training subjects, 1 validation subject, 1 test subject. Z-score statistics come from the training subjects only.
- **Phase 4 (`39+1`):** pretraining on 39 subjects, calibration on repetitions `{1, 2}` (34 trials), testing on repetitions `{3, 4, 5, 6}`, with per-subject Z-score normalization.
- **Metrics:** *window-level* scores each 200 ms window; *trial-level* scores one decision per trial. The two are not directly comparable.
 
| Model | Description |
| --- | --- |
| Random Forest | `RMS+MAV` and `Hudgins_TD` features, 200 trees |
| LDA | `RMS+MAV` and `Hudgins_TD` features |
| TinyMyoNet | `Conv1d` patch embedding, 2-layer Transformer Encoder |
| M6 | 1D-CNN, zero-shot |
| M7 | 1D-CNN with 2-repetition calibration |
| M9 | 2-stage `Conv1d` + 2-layer Transformer Encoder (`d_model=128`, `nhead=4`) |
 
---
 
## 6. Phase 4 Results
 
### 6.1 Subject Scaling Curve (No Calibration)
 
| Training subjects | 5 | 10 | 20 | 39 |
| --- | --- | --- | --- | --- |
| Random Forest Macro-F1 | 0.206 | 0.255 | 0.280 | 0.318 |
| LDA Macro-F1 | 0.148 | 0.191 | 0.186 | 0.193 |
 
Random Forest improved with more training subjects; LDA levelled off after 10. Variation between test subjects was large.
 
<p align="center"><img src="results/m3_scaling_curve/scaling_curve_macro_f1.png" width="75%" alt="Subject scaling curve"></p>
 
### 6.2 M6, M7 and M9
 
| Model | Level | Macro-F1 (Mean ± Std) | 95% CI (Student's t, n = 8) |
| --- | --- | --- | --- |
| M6, zero-shot | Trial | 0.3259 ± 0.1531 | [0.1979, 0.4539] |
| M7, calibrated | Trial | **0.8779 ± 0.0612** | [0.8267, 0.9290] |
| M6, zero-shot | Window | 0.2224 ± 0.0901 | [0.1470, 0.2977] |
| M7, calibrated | Window | 0.6412 ± 0.0887 | [0.5671, 0.7154] |
| M9, calibrated | Window | 0.6171 ± 0.0734 | [0.5558, 0.6785] |

### 6.3 Paired Statistical Validation (M8)

Exact two-sided paired tests across the same 8 outer test subjects (`S1, S6, S11, S16, S21, S26, S31, S36`), generated by `src/05_phase4_eval/run_m8_stats.py` from `results/m8_paired_subject_scores.csv` (provenance: `results/phase4/m8_exact_paired_stats.json`).

| Comparison | Level | Mean Δ (95% CI) | Improved | Exact Wilcoxon | Paired *t*-test | Cohen's *d_z* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **M7 vs M6** | Trial | `+0.5520` `[+0.3982, +0.7058]` | `8/8` | `W = 0.0`, `p = 0.007812` (`r_rb = +1.00`) | `t(7) = 8.4870`, `p = 0.000062` | `+3.00` |
| **M7 vs M6** | Window | `+0.4189` `[+0.3211, +0.5166]` | `8/8` | `W = 0.0`, `p = 0.007812` (`r_rb = +1.00`) | `t(7) = 10.1288`, `p = 0.000020` | `+3.58` |
| **M7 vs M9** | Window | `+0.0241` `[-0.0049, +0.0531]` | `6/8` | `W = 5.0`, `p = 0.078125` (`r_rb = +0.72`) | `t(7) = 1.9687`, `p = 0.089663` | `+0.70` |

*Shapiro-Wilk normality checks on paired differences: `p = 0.9928` (M7 vs M6 trial), `p = 0.7893` (M7 vs M6 window), `p = 0.3243` (M7 vs M9 window). `p = 0.007812` is the lowest attainable exact two-sided Wilcoxon p-value for `N = 8`. Calibration gives a large, significant gain across all 8 subjects; the difference between `M7` (1D-CNN) and `M9` (Hybrid CNN-Transformer) is not significant at `α = 0.05`.*

<details>
<summary><b>Per-subject Macro-F1</b></summary>
 
| Subject | M6 trial | M6 window | M7 trial | M7 window | M9 window |
| --- | --- | --- | --- | --- | --- |
| S1 | 0.318 | 0.304 | 0.954 | 0.790 | 0.739 |
| S6 | 0.404 | 0.244 | 0.934 | 0.705 | 0.704 |
| S11 | 0.299 | 0.194 | 0.855 | 0.555 | 0.576 |
| S16 | 0.057 | 0.056 | 0.893 | 0.663 | 0.631 |
| S21 | 0.515 | 0.311 | 0.751 | 0.515 | 0.539 |
| S26 | 0.392 | 0.193 | 0.896 | 0.646 | 0.578 |
| S31 | 0.162 | 0.161 | 0.873 | 0.580 | 0.542 |
| S36 | 0.461 | 0.316 | 0.867 | 0.677 | 0.628 |
 
Full report: [`results/m8_statistical_validation.md`](results/m8_statistical_validation.md)
 
</details>
 
### 6.4 M4: Classical Feature and Window-Size Ablation
 
Longer windows and richer features (`Hudgins_TD`) improved both classical models.
 
<details>
<summary><b>Full ablation table</b></summary>
 
| Model | Features | Window (ms) | Macro-F1 (Mean ± Std) |
| --- | --- | --- | --- |
| Random Forest | Hudgins_TD | 400 | **0.6297 ± 0.0723** |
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
 
</details>
 
<p align="center"><img src="results/m4_feature_window_ablation/m4_ablation_plot.png" width="80%" alt="M4 feature and window ablation"></p>
 
---
 
## 7. Calibration and Confidence Figures
 
<p align="center"><img src="results/figures/fig1_loso_benchmark_k0_to_k3.png" width="90%" alt="LOSO benchmark for k = 0 to 3"></p>
 
<p align="center"><img src="results/figures/fig2_40subj_confidence_shift.png" width="65%" alt="Prediction confidence under temperature scaling"><br><sub>Mean top-1 confidence per subject at T = 1.00 and T = 0.35. Confidence is not accuracy.</sub></p>
 
---

## 8. OpenSim Kinematic RMSE (`models/wrist.osim`, Multi-Subject Sweep)

All temperatures (`T = 0.35..1.00`) are exported uniformly through `src/05_opensim/export_sharp_hard_sto.py` (`build_rmse_sweep_json.py`, `check=True`) across **3 outer test subjects (`S1`, `S6`, `S11`)** and **3 movements** (*Thumb up*, *Wrist flexion*, *Fist*). Explore all 14 temperatures and joint trajectories interactively on the [Live RMSE & Trajectory Explorer](https://akashmadhavan-ai.github.io/EMG-Based-Hand-Movement-Recognition-and-OpenSim/#t-0.65).

### 8.1 Multi-Subject, Multi-Movement Summary (Mean RMSE, excl. `pro_sup`)

| Subject | Movement (`trial_id`) | Frames | Best `T` | Best `T` RMSE | `T = 1.00` (Soft) | Hard (`top-1`) | Rest Pose (`0°`) | Beats Rest Pose? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1** | Thumb up (`1`) | 137 | `0.65` / `0.70` | `10.78°` | `10.98°` | `14.65°` | `6.43°` | No |
| **S1** | Wrist flexion (`75`) | 74 | `0.70` / `0.75` | **`9.18°`** | `9.21°` | `14.32°` | `13.57°` | **Yes (`-4.39°`)** |
| **S1** | Fist (`33`) | 38 | `1.00` | `19.07°` | `19.07°` | `22.88°` | `15.71°` | No |
| **S6** | Wrist flexion (`75`) | 45 | `1.00` | **`11.35°`** | `11.35°` | `16.01°` | `13.57°` | **Yes (`-2.22°`)** |
| **S6** | Fist (`33`) | 67 | `0.90` | **`8.71°`** | `8.75°` | `22.55°` | `15.71°` | **Yes (`-7.00°`)** |
| **S11** | Wrist flexion (`75`) | 124 | `0.65` | **`10.93°`** | — | `17.07°` | `13.57°` | **Yes (`-2.64°`)** |

*Note: Wrist flexion (`trial_id 75`) beats the `13.57°` rest-pose baseline on all 3 subjects. For `S1_trial_1` specifically, the uniform sweep including `pro_sup` shows a shallow U-shaped curve: `T = 0.65` (`9.43°`) vs. `T = 1.00` (`9.61°`), `T = 0.35` (`9.87°`), and Hard `top-1` (`12.82°`), where `0°` on 5 of 7 active joints favors the static rest-pose baseline (`6.43°` excl. `pro_sup`).*

**Failure-mode attribution (`S1_eval_logits.npz`):** On `S1` Wrist flexion (`trial_id 75`), the model correctly identifies `M13` as the top class (`44.8%` at `T = 1.00`, `47.0%` at `T = 0.35`), beating the `13.57°` rest-pose baseline (`9.18°` excl. `pro_sup`), while residual `flexion` error (`-25.8°`) stems from probability leakage into `M16` and `M5` (`-45°` relative wrist flexion). On `S1` Fist (`trial_id 33`), the model confuses the trial with `M1` (*Thumb up*, `69.7%` at `T = 1.00` / `72.9%` at `T = 0.35`), explaining both the high finger-flexion errors and why sharpening (`T → 0.35`) degrades RMSE (`19.07° → 22.14°`). In contrast, `S6` Fist achieves `8.71°` at `T = 0.90` (vs. `15.71°` rest pose and `22.55°` hard).


<p align="center"><img src="results/figures/fig3_rmse_heatmap_soft_sharp_hard.png" width="90%" alt="RMSE heatmap"></p>
 
<details>
<summary><b>Joint trajectory plots</b></summary>
 
**Soft (T = 1.00)**  
![Soft mapping RMSE](results/opensim/S1_trial_1_rmse_comparison.png)
 
**Sharp (T = 0.35)**  
![Sharp mapping RMSE](results/opensim/S1_trial_1_sharp_rmse.png)
 
**Hard (top-1)**  
![Hard mapping RMSE](results/opensim/S1_trial_1_hard_rmse.png)
 
</details>
 
---
 
## 9. Stage 2: User Calibration (`3+1+1`, 5 Subjects)
 
Fixed held-out repetitions `{4, 5, 6}`, averaged over seeds `42, 43, 44`.
 
| Calibration reps | Random Forest (RMS+MAV) | TinyMyo (head-only FT) | LDA (RMS+MAV) |
| --- | --- | --- | --- |
| 0 | 24.58% | 17.91% | 18.43% |
| 1 | 65.75% | 44.58% | 30.59% |
| 2 | 82.48% | 57.12% | 36.08% |
| 3 | **91.64%** | 65.10% | 43.92% |
 
At `k = 3`, Random Forest led TinyMyo by 26.54 percentage points.
 
<details>
<summary><b>Per-subject accuracy at k = 3</b></summary>
 
| Subject | Random Forest | TinyMyo | LDA |
| --- | --- | --- | --- |
| S1 | 96.73% | 67.98% | 52.94% |
| S2 | 88.24% | 54.90% | 47.06% |
| S3 | 85.62% | 71.24% | 43.14% |
| S4 | 94.77% | 54.90% | 21.57% |
| S5 | 92.81% | 76.47% | 54.90% |
 
</details>
 
<p align="center"><img src="results/stage2_calibration_3plus1/calibration_curve.png" width="75%" alt="Calibration curve"></p>
 
---
 
## 10. Stage 3: Single-Trial Inspector
 
A local Streamlit app to inspect any held-out trial from repetitions `{4, 5, 6}` of `S1–S5`: filtered waveform, movement label, split confirmation, Random Forest (`k=3`) verdict and top-5 probabilities.
 
![Inspector controls and verdict](results/stage3_demo/single_trial_inspector_S1_M1_rep4_1.png)
 
![Inspector waveform and probabilities](results/stage3_demo/single_trial_inspector_S1_M1_rep4_2.png)
 
---
 
## 11. Prior Audits and Negative Results
 
- **Zero-shot nested LOSO (510 trials):** Random Forest 28.63% accuracy (21.13% macro-F1; manifest reference 29.02%). TinyMyo reached 29.80% without warmup and 28.24% with 5-epoch warmup.
- **Masked autoencoding plateaued:** masked MSE stalled (1.014 → 0.988), and `full_ft` (27.45%) did not beat `scratch` (28.24%).
- **Zero-shot class collapse:** movements `M2–M5` reached 0% recall, and movement `M9` absorbed 40.0% of `M10` and `M11`.
- **INT8 quantization:** size fell (0.376 → 0.280 MB) but CPU latency rose (0.886 → 1.705 ms).
- **Hybrid CNN-Transformer:** no significant gain or loss against the calibrated 1D-CNN at window level.
- **OpenSim `Arm26`:** it exposes only shoulder and elbow coordinates, so it is kept as an archived smoke test.
 
<details>
<summary><b>Diagnostic figures</b></summary>
 
![Audited confusion matrix](results/plots/confusion_matrix_audited.png)
 
![TinyMyo confusion matrix](results/figures/tinymyo_trial_confusion_matrix.png)
 
![TinyMyo per-class F1](results/figures/tinymyo_trial_per_class_f1.png)
 
![Archived Arm26 preview](results/m10_opensim/m10_arm26_preview.png)
 
</details>
 
---
 
## 12. Repository Structure and Reproduction
 
```text
├── app/single_trial_inspector.py
├── archive/opensim_arm26_smoke_test/
├── config/                  # Movement labels and project spec
├── data/                    # Processed data and manifests
├── docs/                    # GitHub Pages interactive explorer (index.html, data/rmse_sweep.json)
├── models/                  # arm26.osim, wrist.osim
├── notebooks/kaggle/        # myoaudit-1.ipynb
├── research/                # Configurations, audits, manifests
├── results/                 # CSVs, figures, reports
└── src/
    ├── 01_preprocessing/
    ├── 02_ml_baseline/
    ├── 03_audit/  03_baselines/  03_train/
    ├── 04_eval/   04_tinymyo/
    ├── 05_opensim/  05_phase4_eval/
    └── 06_audit/
```
 
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install streamlit
 
python src/05_phase4_eval/run_m8_stats.py
python src/04_tinymyo/eval_calibration_3plus1.py
streamlit run app/single_trial_inspector.py
```
 
---
 
## 13. Researcher and Disclaimer
 
**Akash Madhavan**: B.Tech (Artificial Intelligence and Data Science), Diploma (Computer Engineering)
 
*Research interests: Applied AI/ML, Biomedical Signal Processing, sEMG, Human Movement Recognition, Musculoskeletal Simulation.*
 
*This project is for research and educational purposes only. It is not a clinically validated system and must not be used for diagnosis, treatment decisions or patient care.*
 
Released under the [MIT License](LICENSE).
 
