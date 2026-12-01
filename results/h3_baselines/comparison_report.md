# h3_baselines — task h3_multiclass

Seeds [0, 1, 2] × same folds. Pooled out-of-fold macro-F1 with 95 % bootstrap CI (2000 resamples of exams, metric averaged over seeds). Δ = reference (late_fusion) − model; p = share of bootstrap samples in which the reference is not better.

| Model | Macro-F1 (folds) | Bal. acc. | AUC | Macro-F1 OOF [95 % CI] | Δ vs ref [95 % CI] | p |
|---|---|---|---|---|---|---|
| octa_only | 0.490 ± 0.076 | 0.504 | 0.832 | 0.499 [0.433, 0.550] | +0.227 [+0.164, +0.286] | 0.000 |
| oct_only | 0.668 ± 0.116 | 0.670 | 0.939 | 0.684 [0.599, 0.752] | +0.042 [-0.020, +0.111] | 0.089 |
| late_fusion | 0.730 ± 0.091 | 0.744 | 0.936 | 0.726 [0.650, 0.787] | — | — |
| age_only | 0.221 ± 0.071 | 0.336 | 0.672 | 0.240 [0.186, 0.293] | +0.486 [+0.403, +0.559] | 0.000 |

## F1 per class (out-of-fold, mean over seeds)

| Model | NORMAL | AMD | CNV | DR | CSC | RVO |
|---|---|---|---|---|---|---|
| octa_only | 0.72 | 0.60 | 0.13 | 0.68 | 0.11 | 0.75 |
| oct_only | 0.89 | 0.72 | 0.57 | 0.71 | 0.65 | 0.57 |
| late_fusion | 0.87 | 0.72 | 0.66 | 0.74 | 0.65 | 0.72 |
| age_only | 0.10 | 0.61 | 0.20 | 0.31 | 0.13 | 0.10 |