### M6 vs M7 vs M9 Benchmark Comparison (8 Outer Test Subjects)

| Model | Regime | Macro-F1 (Mean ± Std) | Delta vs M7 |
| :--- | :--- | :---: | :---: |
| **M6: 1D-CNN** | Zero-shot | 0.4589 ± 0.1306 | -0.4275 |
| **M7: 1D-CNN** | 2-trial calibration | **0.8864 ± 0.0596** | **0.0000** |
| **M9: Hybrid CNN-Transformer** | 2-trial calibration (window-level) | 0.6172 ± 0.0734 | -0.2692 |

#### M9 Per-Subject Breakdown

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