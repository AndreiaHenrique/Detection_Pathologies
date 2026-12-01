# h4a_common — task h4a_common

Seeds [0, 1, 2, 3, 4] × same folds. Pooled out-of-fold macro-F1 with 95 % bootstrap CI (2000 resamples of exams). Δ = model − oct_only (paired bootstrap); p = share of resamples in which Δ ≤ 0.

## Single models (metric averaged over seeds)

| Model | Macro-F1 (folds) | Bal. acc. | AUC | Accuracy | Macro-F1 OOF [95 % CI] | Δ [95 % CI] | p |
|---|---|---|---|---|---|---|---|
| octa_only | 0.740 ± 0.062 | 0.748 | 0.914 | 0.759 | 0.741 [0.678, 0.799] | -0.097 [-0.156, -0.041] | 1.000 |
| oct_only | 0.835 ± 0.075 | 0.823 | 0.966 | 0.858 | 0.838 [0.786, 0.881] | — | — |
| late_fusion | 0.856 ± 0.059 | 0.844 | 0.968 | 0.869 | 0.859 [0.807, 0.901] | +0.021 [-0.009, +0.053] | 0.081 |
| hier_none | 0.858 ± 0.052 | 0.845 | 0.974 | 0.872 | 0.860 [0.811, 0.900] | +0.022 [-0.013, +0.054] | 0.099 |
| hier_BCA | 0.874 ± 0.070 | 0.861 | 0.979 | 0.891 | 0.876 [0.831, 0.911] | +0.038 [+0.007, +0.068] | 0.006 |
| age_only | 0.555 ± 0.074 | 0.592 | 0.784 | 0.592 | 0.561 [0.482, 0.632] | -0.277 [-0.359, -0.195] | 1.000 |

F1 per class (single, out-of-fold):

| Model | NORMAL | AMD | DR |
|---|---|---|---|
| octa_only | 0.81 | 0.64 | 0.77 |
| oct_only | 0.89 | 0.83 | 0.79 |
| late_fusion | 0.89 | 0.82 | 0.86 |
| hier_none | 0.89 | 0.85 | 0.83 |
| hier_BCA | 0.92 | 0.88 | 0.84 |
| age_only | 0.67 | 0.62 | 0.39 |

## Seed ensemble (mean of the probabilities of all seeds) — primary analysis

| Model | Accuracy | Macro-F1 OOF [95 % CI] | Δ [95 % CI] | p |
|---|---|---|---|---|
| octa_only | 0.793 | 0.774 [0.701, 0.839] | -0.066 [-0.141, +0.007] | 0.964 |
| oct_only | 0.858 | 0.840 [0.768, 0.896] | — | — |
| late_fusion | 0.899 | 0.894 [0.838, 0.940] | +0.054 [+0.004, +0.108] | 0.017 |
| hier_none | 0.893 | 0.885 [0.828, 0.935] | +0.045 [-0.003, +0.097] | 0.036 |
| hier_BCA | 0.923 | 0.912 [0.860, 0.955] | +0.072 [+0.021, +0.128] | 0.003 |
| age_only | 0.592 | 0.561 [0.482, 0.632] | -0.279 [-0.372, -0.184] | 1.000 |

F1 per class (ensemble, out-of-fold):

| Model | NORMAL | AMD | DR |
|---|---|---|---|
| octa_only | 0.84 | 0.67 | 0.82 |
| oct_only | 0.89 | 0.81 | 0.82 |
| late_fusion | 0.91 | 0.86 | 0.91 |
| hier_none | 0.91 | 0.87 | 0.87 |
| hier_BCA | 0.94 | 0.93 | 0.87 |
| age_only | 0.67 | 0.62 | 0.39 |