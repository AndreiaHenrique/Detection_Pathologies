# h3_tuning — task h3_multiclass

Seeds [0, 1, 2] × same folds. Pooled out-of-fold macro-F1 with 95 % bootstrap CI (2000 resamples of exams, metric averaged over seeds). Δ = reference (hier_BCA_tuned) − model; p = share of bootstrap samples in which the reference is not better.

| Model | Macro-F1 (folds) | Bal. acc. | AUC | Macro-F1 OOF [95 % CI] | Δ vs ref [95 % CI] | p |
|---|---|---|---|---|---|---|
| oct_only | 0.668 ± 0.116 | 0.670 | 0.939 | 0.684 [0.599, 0.752] | +0.027 [-0.036, +0.098] | 0.203 |
| late_fusion | 0.730 ± 0.091 | 0.744 | 0.936 | 0.726 [0.650, 0.787] | -0.015 [-0.063, +0.032] | 0.732 |
| hier_none | 0.706 ± 0.097 | 0.717 | 0.935 | 0.731 [0.662, 0.784] | -0.019 [-0.067, +0.028] | 0.771 |
| hier_BCA | 0.674 ± 0.139 | 0.684 | 0.939 | 0.694 [0.622, 0.755] | +0.017 [-0.033, +0.066] | 0.256 |
| hier_BCA_tuned | 0.697 ± 0.103 | 0.739 | 0.946 | 0.711 [0.638, 0.771] | — | — |
| hier_none_tuned | 0.689 ± 0.120 | 0.747 | 0.939 | 0.681 [0.607, 0.742] | +0.030 [-0.016, +0.077] | 0.102 |

## F1 per class (out-of-fold, mean over seeds)

| Model | NORMAL | AMD | CNV | DR | CSC | RVO |
|---|---|---|---|---|---|---|
| oct_only | 0.89 | 0.72 | 0.57 | 0.71 | 0.65 | 0.57 |
| late_fusion | 0.87 | 0.72 | 0.66 | 0.74 | 0.65 | 0.72 |
| hier_none | 0.89 | 0.76 | 0.60 | 0.77 | 0.64 | 0.73 |
| hier_BCA | 0.89 | 0.68 | 0.54 | 0.74 | 0.65 | 0.67 |
| hier_BCA_tuned | 0.89 | 0.74 | 0.58 | 0.74 | 0.67 | 0.66 |
| hier_none_tuned | 0.88 | 0.72 | 0.68 | 0.65 | 0.57 | 0.59 |