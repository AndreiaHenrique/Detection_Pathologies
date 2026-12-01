# Task-selection pilot — results

Primary metric: **macro_f1** (mean ± std over folds)

| Task | Model | Macro-F1 | Balanced acc. | AUC |
|---|---|---|---|---|
| h1_binary | late_fusion | 0.864 ± 0.042 | 0.866 ± 0.040 | 0.953 ± 0.023 |
| h1_binary | oct_only | 0.855 ± 0.021 | 0.856 ± 0.020 | 0.942 ± 0.017 |
| h1_binary | octa_only | 0.819 ± 0.026 | 0.820 ± 0.026 | 0.921 ± 0.015 |
| h2_grouped | late_fusion | 0.739 ± 0.127 | 0.735 ± 0.122 | 0.952 ± 0.025 |
| h2_grouped | oct_only | 0.683 ± 0.085 | 0.684 ± 0.095 | 0.917 ± 0.040 |
| h2_grouped | octa_only | 0.581 ± 0.180 | 0.594 ± 0.165 | 0.845 ± 0.133 |
| h3_multiclass | late_fusion | 0.643 ± 0.082 | 0.637 ± 0.071 | 0.914 ± 0.060 |
| h3_multiclass | oct_only | 0.598 ± 0.040 | 0.615 ± 0.037 | 0.902 ± 0.041 |
| h3_multiclass | octa_only | 0.518 ± 0.085 | 0.515 ± 0.082 | 0.827 ± 0.094 |

## Decision matrix

| Task | N | Multimodal gain | Headroom | Mean std | Min class | Clinical | **Score** | Rank |
|---|---|---|---|---|---|---|---|---|
| h3_multiclass | 204 | +0.045 | 0.357 | 0.069 | 10 | 5 | **0.687** | 1 |
| h2_grouped | 204 | +0.056 | 0.261 | 0.131 | 24 | 4 | **0.521** | 2 |
| h1_binary | 499 | +0.009 | 0.136 | 0.030 | 249 | 3 | **0.350** | 3 |

Weights: multimodal_gain 0.35, headroom 0.20, stability 0.20, min_class_support 0.15, clinical_relevance 0.10. Each criterion is min-max normalised across tasks.