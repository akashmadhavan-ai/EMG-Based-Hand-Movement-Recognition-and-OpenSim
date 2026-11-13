# EMG-Based Hand Movement Recognition and OpenSim Analysis

**Researcher:** Akash Madhavan  
**Project Status:** Research and Development in Progress  
**Repository Visibility:** Private

---

## 1. Project Overview

This research project focuses on the analysis of surface Electromyography (sEMG) signals, hand movement recognition using machine learning, and exploratory musculoskeletal analysis using OpenSim.

The NinaPro DB2 dataset is used as the primary source of EMG recordings. The project investigates signal processing, feature extraction, statistical patterns across subjects, and the performance of machine learning models under subject-independent evaluation.

Separately, OpenSim is used to investigate muscle mechanics, including muscle lengths, moment arms, force estimates, and elbow joint torque.

The EMG classification and OpenSim experiments are currently separate research components. Their integration is a future research objective.

## 2. Research Objectives

- Process and analyse surface EMG signals.
- Investigate EMG signal characteristics across multiple subjects.
- Extract meaningful features from EMG recordings.
- Study hand movement patterns using statistical analysis.
- Develop machine learning models for hand movement classification.
- Evaluate subject-independent model performance.
- Investigate the limitations of cross-subject movement recognition.
- Explore musculoskeletal mechanics using OpenSim.
- Investigate potential future integration between EMG analysis and musculoskeletal simulation.

## 3. Dataset

**Dataset:** NinaPro DB2

**Dataset source:** https://ninapro.hevs.ch/instructions/DB2.html

### Current experimental subset

| Parameter                | Current configuration |
| ------------------------ | --------------------: |
| Subjects                 |                     5 |
| EMG channels             |                    12 |
| Movement labels          |                    17 |
| Repetitions per movement |                     6 |
| Sampling frequency       |               2000 Hz |
| Total trials             |                   510 |

The current experiments use a subset of five subjects from NinaPro DB2.

The full NinaPro DB2 dataset contains additional subjects and movement recordings. Therefore, the current findings should not be interpreted as representative of the entire dataset or the general population.

Original dataset redistribution and publication of derived data are subject to the dataset's applicable terms.

## 4. Research Methodology

The project follows the research workflow below.

### 4.1 EMG Data Inspection

- Inspect dataset structure.
- Examine EMG channels and signal characteristics.
- Inspect movement labels and stimulus information.
- Examine trial repetitions and boundaries.

### 4.2 Signal Processing

- Apply Butterworth bandpass filtering.
- Investigate signal consistency.
- Extract movement-related trial segments.
- Validate trial boundaries and processed signals.

### 4.3 Feature Extraction

Currently implemented trial-level features:

- Root Mean Square (RMS)
- Mean Absolute Value (MAV)

These features are extracted from 12 EMG channels.

### 4.4 Statistical Analysis

- Cross-subject EMG comparison.
- Movement-wise feature analysis.
- Subject movement profile analysis.
- Movement ranking consistency.
- RMS and MAV ranking agreement.
- Friedman statistical significance testing.
- Normalization and variability analysis.

### 4.5 Machine Learning

- Trial-level dataset preparation.
- Feature configuration analysis.
- Leave-One-Subject-Out Cross-Validation (LOSO).
- Baseline model training.
- Confusion matrix analysis.
- Subject-wise performance analysis.
- Movement-level classification error analysis.

### 4.6 OpenSim Analysis

Exploratory musculoskeletal simulations using the OpenSim Arm26 model.

Investigated parameters:

- Muscle lengths.
- Muscle moment arms.
- Muscle activation.
- Muscle force estimates.
- Elbow joint torque estimates.

### 4.7 Planned Research Extensions

- Time-window feature extraction.
- Advanced machine learning and deep learning.
- Improved cross-subject generalization.
- Further OpenSim validation.
- Potential EMG–OpenSim integration.
- Interactive research platform development.

## 5. Technologies and Tools

| Technology     | Application                            |
| -------------- | -------------------------------------- |
| Python         | Research implementation                |
| NumPy          | Numerical computation                  |
| Pandas         | Dataset processing                     |
| SciPy          | Signal processing                      |
| Scikit-learn   | Machine learning                       |
| Matplotlib     | Data visualization                     |
| Statsmodels    | Statistical analysis                   |
| OpenSim 4.6    | Musculoskeletal simulation             |
| Git and GitHub | Version control and project management |

Planned technologies:

- PyTorch
- React
- FastAPI

These planned technologies are not represented as completed project implementations.

## 6. Machine Learning Models

### Implemented baseline models

1. Dummy Classifier
2. Logistic Regression
3. K-Nearest Neighbors (KNN)
4. Support Vector Machine (SVM with RBF kernel)
5. Random Forest

### Feature configurations

| Feature configuration | Number of features |
| --------------------- | -----------------: |
| RMS only              |                 12 |
| MAV only              |                 12 |
| RMS + MAV             |                 24 |

### Planned models

- Convolutional Neural Networks (CNN)
- Long Short-Term Memory (LSTM)
- Gated Recurrent Units (GRU)
- CNN-LSTM
- Temporal Convolutional Networks (TCN)
- Transformer architectures
- Graph Neural Networks (GNN)

These models are planned research extensions and have not yet been validated in the current baseline experiments.

## 7. Machine Learning Evaluation

The baseline classification experiments use Leave-One-Subject-Out Cross-Validation (LOSO).

### Experimental configuration

| Parameter                | Value |
| ------------------------ | ----: |
| Subjects                 |     5 |
| Movement classes         |    17 |
| Total trials             |   510 |
| Training trials per fold |   408 |
| Testing trials per fold  |   102 |
| Validation strategy      |  LOSO |
| Number of folds          |     5 |

Each fold uses four subjects for training and holds out the remaining subject for testing.

### Current baseline results

| Feature set | Model         | Mean Accuracy | Mean Macro-F1 |
| ----------- | ------------- | ------------: | ------------: |
| RMS only    | Random Forest |        28.04% |        19.95% |
| MAV only    | Random Forest |        27.45% |        21.32% |
| RMS + MAV   | Random Forest |        28.63% |        21.13% |

### Best observed results

- **Best mean accuracy:** 28.63% — Random Forest with RMS + MAV.
- **Best mean macro-F1:** 21.32% — Random Forest with MAV only.

These results are based on the current five-subject experimental subset.

The results indicate limited cross-subject generalization. Further investigation is required to understand subject-specific differences and improve classification performance.

## 8. OpenSim Musculoskeletal Analysis

OpenSim 4.6 is used for exploratory musculoskeletal analysis.

**Model:** Arm26

### Investigated components

- Muscle length analysis.
- Muscle moment arm analysis.
- Muscle activation analysis.
- Muscle force estimation.
- Elbow joint torque estimation.

### Muscles investigated

- Biceps Brachii Long Head (BIClong)
- Biceps Brachii Short Head (BICshort)
- Triceps Brachii Long Head (TRIlong)
- Triceps Brachii Lateral Head (TRIlat)
- Triceps Brachii Medial Head (TRImed)
- Brachialis (BRA)

### Simulation configuration

The exploratory experiments investigate elbow flexion angles:

- 0°
- 30°
- 60°
- 90°
- 120°

The simulation results are model-based estimates and should not be interpreted as direct biological measurements.

## 9. Current Project Implementation Status

| Research component              | Status      |
| ------------------------------- | ----------- |
| Dataset inspection              | Implemented |
| EMG signal filtering            | Implemented |
| Trial segmentation              | Implemented |
| RMS and MAV extraction          | Implemented |
| EMG statistical analysis        | Implemented |
| Cross-subject analysis          | Implemented |
| Movement ranking analysis       | Implemented |
| Trial-level ML dataset          | Implemented |
| Feature configuration analysis  | Implemented |
| LOSO cross-validation           | Implemented |
| Baseline model training         | Implemented |
| Classification error analysis   | Implemented |
| OpenSim exploratory experiments | Implemented |
| Window-level feature extraction | Pending     |
| Advanced deep learning          | Planned     |
| Further OpenSim validation      | Ongoing     |
| EMG–OpenSim integration         | Pending     |
| Interactive research platform   | Planned     |

## 10. Research Limitations

The current project has the following limitations:

1. The experiments currently use only five subjects.
2. The movement label mapping requires continued verification against the official dataset documentation.
3. Cross-subject classification performance is limited.
4. Subject-specific signal variations may affect model generalization.
5. Advanced deep-learning architectures have not yet been implemented and validated.
6. OpenSim outputs are model-based estimates rather than direct muscle force measurements.
7. EMG classification and OpenSim simulations have not yet been integrated.
8. The project is a research and development platform, not a clinically validated medical device.

## 11. Future Research Work

The planned research activities include:

- Implementing time-window-based EMG feature extraction.
- Investigating additional EMG features.
- Evaluating advanced machine learning and deep-learning architectures.
- Improving subject-independent classification.
- Investigating subject-specific performance differences.
- Extending statistical and experimental validation.
- Further validating OpenSim simulation assumptions and outputs.
- Investigating scientifically defensible EMG–OpenSim integration.
- Developing an interactive research platform for EMG analysis and visualization.

## 12. Researcher

**Akash Madhavan**

### Educational Background

- **B.Tech – Artificial Intelligence and Data Science (AI & DS)**  
  Suguna College of Engineering

- **Diploma – Computer Science Engineering**  
  Suguna Polytechnic College

### Research Interests

- Artificial Intelligence and Machine Learning
- Biomedical Signal Processing
- Surface Electromyography
- Human Movement Recognition
- Musculoskeletal Simulation
- Healthcare Technology

This repository documents ongoing independent research and development activities.

---

**Disclaimer:** This project is intended for research and educational purposes. It is not a clinically validated system and must not be used for medical diagnosis, treatment decisions, or patient care.
