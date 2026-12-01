# Preprocessing ablation — task H3 (late-fusion baseline)

Sequential one-factor-at-a-time design. Each option: 3 seeds × same 5 folds. Metric: **macro_f1** (mean ± std over all fold×seed runs). Decision rule (fixed beforehand): the first option of each stage is kept unless another option is better by ≥ 0.01.

## 1_bscan_crop

*Should the OCT B-scans be cropped around the retina instead of squashing the full depth?*

| Option | Macro-F1 | Seed std | Bal. acc. | AUC | F1 NORMAL | F1 AMD | F1 CNV | F1 DR | F1 CSC | F1 RVO | Time (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full_depth **(chosen)** | 0.602 ± 0.093 | 0.029 | 0.604 | 0.914 | 0.91 | 0.74 | 0.27 | 0.73 | 0.56 | 0.57 | 4 |
| retina_crop | 0.604 ± 0.079 | 0.001 | 0.607 | 0.916 | 0.90 | 0.75 | 0.21 | 0.70 | 0.57 | 0.62 | 5 |

Decision: **full_depth**

## 2_oct_representation

*Which representation of the OCT modality? (OCTA projections are always used)*

| Option | Macro-F1 | Seed std | Bal. acc. | AUC | F1 NORMAL | F1 AMD | F1 CNV | F1 DR | F1 CSC | F1 RVO | Time (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1_central_bscans | 0.602 ± 0.093 | 0.029 | 0.604 | 0.914 | 0.91 | 0.74 | 0.27 | 0.73 | 0.56 | 0.57 | 0 |
| B2_oct_projections | 0.619 ± 0.099 | 0.009 | 0.630 | 0.915 | 0.86 | 0.67 | 0.55 | 0.65 | 0.48 | 0.70 | 6 |
| B3_spread_bscans | 0.595 ± 0.119 | 0.019 | 0.598 | 0.902 | 0.85 | 0.71 | 0.22 | 0.75 | 0.49 | 0.70 | 18 |
| B4_projections_and_bscans **(chosen)** | 0.681 ± 0.131 | 0.026 | 0.674 | 0.949 | 0.89 | 0.72 | 0.60 | 0.76 | 0.63 | 0.60 | 20 |

Decision: **B4_projections_and_bscans**

## 3_projection_resolution

*Resolution of the en-face projections (native 400x400)?*

| Option | Macro-F1 | Seed std | Bal. acc. | AUC | F1 NORMAL | F1 AMD | F1 CNV | F1 DR | F1 CSC | F1 RVO | Time (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| px224 | 0.681 ± 0.131 | 0.026 | 0.674 | 0.949 | 0.89 | 0.72 | 0.60 | 0.76 | 0.63 | 0.60 | 0 |
| px384 **(chosen)** | 0.727 ± 0.111 | 0.035 | 0.727 | 0.939 | 0.88 | 0.73 | 0.71 | 0.75 | 0.67 | 0.69 | 34 |

Decision: **px384**

## 4_normalization

*Intensity normalisation?*

| Option | Macro-F1 | Seed std | Bal. acc. | AUC | F1 NORMAL | F1 AMD | F1 CNV | F1 DR | F1 CSC | F1 RVO | Time (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| imagenet **(chosen)** | 0.727 ± 0.111 | 0.035 | 0.727 | 0.939 | 0.88 | 0.73 | 0.71 | 0.75 | 0.67 | 0.69 | 0 |
| zscore_per_representation | 0.709 ± 0.081 | 0.006 | 0.710 | 0.941 | 0.87 | 0.74 | 0.61 | 0.77 | 0.66 | 0.66 | 34 |

Decision: **imagenet**

## 5_laterality_and_flip

*OS/OD alignment vs. vertical-flip augmentation (they partly cancel each other)?*

| Option | Macro-F1 | Seed std | Bal. acc. | AUC | F1 NORMAL | F1 AMD | F1 CNV | F1 DR | F1 CSC | F1 RVO | Time (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| align_no_flip | 0.671 ± 0.068 | 0.011 | 0.659 | 0.937 | 0.87 | 0.75 | 0.24 | 0.79 | 0.74 | 0.71 | 32 |
| no_align_vertical_flip **(chosen)** | 0.730 ± 0.091 | 0.020 | 0.744 | 0.936 | 0.87 | 0.72 | 0.66 | 0.74 | 0.65 | 0.72 | 31 |
| align_and_vertical_flip | 0.727 ± 0.111 | 0.035 | 0.727 | 0.939 | 0.88 | 0.73 | 0.71 | 0.75 | 0.67 | 0.69 | 0 |

Decision: **no_align_vertical_flip**

## Final preprocessing (overrides)

```
data.align_os_to_od=false
modalities.oct_proj.size=384
modalities.octa_proj.size=384
model.modalities=[octa_proj, oct_proj, oct_bscan_stack]
train.accum_steps=2
train.batch_size=8
```