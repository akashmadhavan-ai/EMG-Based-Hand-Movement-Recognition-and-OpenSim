# M8 Paired Statistical Validation (Audited, Leak-Free)

All comparisons use **paired per-subject Macro-F1 scores** across the exact same **8 outer test subjects** (`S1, S6, S11, S16, S21, S26, S31, S36`), with Holm-Bonferroni correction across the 4 tests ($\alpha = 0.05$).

## 1. Descriptive Statistics & Confidence Intervals

| Model & Granularity | Mean ± Std | Median | Student-$t$ 95% CI | Bootstrap 95% CI |
| :--- | :---: | :---: | :---: | :---: |
| M6: 1D-CNN (Zero-shot, Trial) | 0.3259 ± 0.1531 | 0.3548 | [0.1979, 0.4539] | [0.2230, 0.4196] |
| M6: 1D-CNN (Zero-shot, Window) | 0.2224 ± 0.0901 | 0.2189 | [0.1470, 0.2977] | [0.1616, 0.2791] |
| M7: 1D-CNN (2-rep / 34-trial, Trial) | 0.8779 ± 0.0612 | 0.8834 | [0.8267, 0.9290] | [0.8349, 0.9141] |
| M7: 1D-CNN (2-rep / 34-trial, Window) | 0.6412 ± 0.0887 | 0.6544 | [0.5671, 0.7154] | [0.5842, 0.7000] |
| M9: CNN-Transformer (2-rep / 34-trial, Window) | 0.6171 ± 0.0734 | 0.6030 | [0.5558, 0.6785] | [0.5725, 0.6667] |

## 2. Paired Hypothesis Tests (Holm-Bonferroni Corrected)

| Comparison | Mean Δ | Δ Bootstrap 95% CI | Wilcoxon $W$ | Wilcoxon $p$ (Holm) | Paired $t$-test $p$ (Holm) | Cohen's $d_z$ | Significant? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M7 vs M6 (Trial-level)** | +0.5520 | [0.4302, 0.6683] | 0.0 | 0.0078 (0.0312) | 6.24e-05 (1.25e-04) | 3.00 | Yes |
| **M7 vs M6 (Window-level)** | +0.4189 | [0.3400, 0.4910] | 0.0 | 0.0078 (0.0312) | 1.97e-05 (5.90e-05) | 3.58 | Yes |
| **M9 vs M6 (Window-level)** | +0.3947 | [0.3274, 0.4611] | 0.0 | 0.0078 (0.0312) | 1.21e-05 (4.84e-05) | 3.85 | Yes |
| **M7 vs M9 (Window-level)** | +0.0241 | [0.0012, 0.0455] | 5.0 | 0.0781 (0.0781) | 8.97e-02 (8.97e-02) | 0.70 | No |
