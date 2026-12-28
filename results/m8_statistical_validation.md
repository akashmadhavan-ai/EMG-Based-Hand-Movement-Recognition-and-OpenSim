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