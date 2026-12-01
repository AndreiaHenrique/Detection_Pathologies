# h3_attention — task h3_multiclass

Seeds [0, 1, 2] × same folds. Pooled out-of-fold macro-F1 with 95 % bootstrap CI (2000 resamples of exams, metric averaged over seeds). Δ = reference (hier_BCA) − model; p = share of bootstrap samples in which the reference is not better.

| Model | Macro-F1 (folds) | Bal. acc. | AUC | Macro-F1 OOF [95 % CI] | Δ vs ref [95 % CI] | p |
|---|---|---|---|---|---|---|
| oct_only | 0.668 ± 0.116 | 0.670 | 0.939 | 0.684 [0.599, 0.752] | +0.010 [-0.049, +0.072] | 0.362 |
| late_fusion | 0.730 ± 0.091 | 0.744 | 0.936 | 0.726 [0.650, 0.787] | -0.032 [-0.085, +0.020] | 0.884 |
| hier_none | 0.706 ± 0.097 | 0.717 | 0.935 | 0.731 [0.662, 0.784] | -0.036 [-0.081, +0.010] | 0.934 |
| hier_B | 0.706 ± 0.105 | 0.708 | 0.946 | 0.717 [0.642, 0.777] | -0.022 [-0.073, +0.029] | 0.806 |
| hier_BC | 0.650 ± 0.116 | 0.646 | 0.940 | 0.660 [0.580, 0.725] | +0.034 [-0.023, +0.098] | 0.120 |
| hier_BCA | 0.674 ± 0.139 | 0.684 | 0.939 | 0.694 [0.622, 0.755] | — | — |
| hier_A | 0.647 ± 0.129 | 0.669 | 0.923 | 0.675 [0.592, 0.739] | +0.019 [-0.035, +0.075] | 0.247 |

## F1 per class (out-of-fold, mean over seeds)

| Model | NORMAL | AMD | CNV | DR | CSC | RVO |
|---|---|---|---|---|---|---|
| oct_only | 0.89 | 0.72 | 0.57 | 0.71 | 0.65 | 0.57 |
| late_fusion | 0.87 | 0.72 | 0.66 | 0.74 | 0.65 | 0.72 |
| hier_none | 0.89 | 0.76 | 0.60 | 0.77 | 0.64 | 0.73 |
| hier_B | 0.89 | 0.75 | 0.62 | 0.75 | 0.62 | 0.67 |
| hier_BC | 0.88 | 0.72 | 0.39 | 0.74 | 0.60 | 0.63 |
| hier_BCA | 0.89 | 0.68 | 0.54 | 0.74 | 0.65 | 0.67 |
| hier_A | 0.88 | 0.70 | 0.59 | 0.71 | 0.58 | 0.58 |