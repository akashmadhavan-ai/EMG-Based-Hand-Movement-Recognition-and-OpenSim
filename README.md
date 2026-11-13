# EMG-Based Hand Movement Recognition and OpenSim Analysis

## 1. Project Overview

This research project focuses on analysing surface EMG signals,
recognizing hand movements using machine learning, and exploring
musculoskeletal mechanics using OpenSim.

The project uses the NinaPro DB2 dataset as its primary EMG data source.

## 2. Project Objectives

- Process and analyse surface EMG signals.
- Extract meaningful EMG features.
- Classify hand movements using machine learning.
- Study subject-independent model performance.
- Investigate advanced deep learning architectures.
- Analyse muscle mechanics using OpenSim.
- Explore future EMG-OpenSim integration.

## 3. Dataset

Dataset: NinaPro DB2

Current research subset:
- Subjects: 5
- EMG Channels: 12
- Movement Labels: 17
- Repetitions: 6
- Sampling Frequency: 2000 Hz

Note: The full NinaPro DB2 dataset contains more subjects
and movement information. This project currently uses a
five-subject subset.

## 4. Methodology

1. Research Foundation
2. EMG Signal Processing
3. Feature Extraction
4. Time Window Analysis
5. Error Analysis
6. Machine Learning
7. Statistical Analysis
8. Advanced Machine Learning
9. OpenSim Simulations
10. EMG-OpenSim Integration
11. Research Platform Development

## 5. Technologies

- Python
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib
- PyTorch (planned)
- OpenSim
- React (planned)
- FastAPI (planned)

## 6. Machine Learning Models

Implemented:
- Logistic Regression
- K-Nearest Neighbors
- Support Vector Machine
- Random Forest
- Dummy Classifier

Planned experiments:
- CNN
- LSTM
- GRU
- CNN-LSTM
- TCN
- Transformer
- Graph Neural Networks

## 7. Evaluation

The baseline models are evaluated using
Leave-One-Subject-Out Cross-Validation (LOSO).

Current best baseline:
- Model: Random Forest
- Features: RMS + MAV
- Mean Accuracy: 28.63%
- Mean Macro F1: 21.13%

These results represent the current five-subject
experimental subset and are not clinical results.

## 8. OpenSim Experiments

- Muscle Length Analysis
- Muscle Moment Arm Analysis
- Muscle Force Estimation
- Elbow Joint Torque Analysis

## 9. Project Status

Research and development in progress.

## 10. Limitations

- Current experiments use only five subjects.
- Movement label mapping requires verification.
- Advanced deep-learning models are not yet validated.
- EMG and OpenSim integration is not yet validated.
- This is a research project, not a clinical device.

## 11. Future Work

- Time-window feature engineering
- Advanced machine learning
- Subject-independent model improvement
- EMG-OpenSim integration
- Interactive research platform

## 12. Author

Research and Development Project