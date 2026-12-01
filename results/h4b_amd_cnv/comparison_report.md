# h4b_amd_cnv — task h4b_amd_cnv

Seeds [0, 1, 2, 3, 4] × same folds. Pooled out-of-fold macro-F1 with 95 % bootstrap CI (2000 resamples of exams). Δ = model − oct_only (paired bootstrap); p = share of resamples in which Δ ≤ 0.

## Single models (metric averaged over seeds)

| Model | Macro-F1 (folds) | Bal. acc. | AUC | Accuracy | Macro-F1 OOF [95 % CI] | Δ [95 % CI] | p |
|---|---|---|---|---|---|---|---|
| octa_only | 0.766 ± 0.122 | 0.772 | 0.901 | 0.779 | 0.775 [0.720, 0.823] | -0.063 [-0.117, -0.012] | 0.992 |
| oct_only | 0.831 ± 0.079 | 0.818 | 0.961 | 0.851 | 0.838 [0.787, 0.884] | — | — |
| late_fusion | 0.856 ± 0.089 | 0.844 | 0.970 | 0.869 | 0.865 [0.820, 0.905] | +0.027 [-0.009, +0.063] | 0.072 |
| hier_none | 0.840 ± 0.093 | 0.826 | 0.960 | 0.860 | 0.847 [0.802, 0.890] | +0.009 [-0.029, +0.046] | 0.284 |
| hier_BCA | 0.821 ± 0.113 | 0.822 | 0.962 | 0.850 | 0.831 [0.787, 0.872] | -0.007 [-0.049, +0.035] | 0.613 |
| age_only | 0.500 ± 0.043 | 0.524 | 0.718 | 0.544 | 0.511 [0.434, 0.580] | -0.327 [-0.412, -0.239] | 1.000 |

F1 per class (single, out-of-fold):

| Model | NORMAL | AMD_CNV | DR |
|---|---|---|---|
| octa_only | 0.81 | 0.71 | 0.80 |
| oct_only | 0.88 | 0.81 | 0.82 |
| late_fusion | 0.88 | 0.84 | 0.87 |
| hier_none | 0.89 | 0.83 | 0.82 |
| hier_BCA | 0.88 | 0.85 | 0.77 |
| age_only | 0.62 | 0.56 | 0.35 |

## Seed ensemble (mean of the probabilities of all seeds) — primary analysis

| Model | Accuracy | Macro-F1 OOF [95 % CI] | Δ [95 % CI] | p |
|---|---|---|---|---|
| octa_only | 0.822 | 0.816 [0.752, 0.872] | -0.058 [-0.124, +0.005] | 0.965 |
| oct_only | 0.883 | 0.874 [0.817, 0.925] | — | — |
| late_fusion | 0.906 | 0.899 [0.848, 0.942] | +0.025 [-0.016, +0.068] | 0.113 |
| hier_none | 0.894 | 0.888 [0.835, 0.933] | +0.014 [-0.024, +0.054] | 0.245 |
| hier_BCA | 0.906 | 0.895 [0.844, 0.939] | +0.021 [-0.022, +0.066] | 0.153 |
| age_only | 0.544 | 0.511 [0.434, 0.580] | -0.363 [-0.454, -0.271] | 1.000 |

F1 per class (ensemble, out-of-fold):

| Model | NORMAL | AMD_CNV | DR |
|---|---|---|---|
| octa_only | 0.85 | 0.77 | 0.83 |
| oct_only | 0.90 | 0.86 | 0.86 |
| late_fusion | 0.92 | 0.88 | 0.89 |
| hier_none | 0.91 | 0.88 | 0.88 |
| hier_BCA | 0.92 | 0.91 | 0.86 |
| age_only | 0.62 | 0.56 | 0.35 |