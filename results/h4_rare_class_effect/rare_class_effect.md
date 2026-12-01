# Effect of the rare classes on NORMAL / AMD / DR

Same 169 exams (6mm NORMAL/AMD/DR), seed ensembles of seeds [0, 1, 2]. Gain = macro-F1 − macro-F1 of the H3 6-class prediction (95 % paired bootstrap CI).

| Model | Evaluation | Macro-F1 | NORMAL | AMD | DR | → rare class | Gain [95 % CI] |
|---|---|---|---|---|---|---|---|
| oct_only | H3, 6-class prediction | 0.835 | 0.91 | 0.78 | 0.82 | 6 | — |
| oct_only | H3, restricted to NORMAL/AMD/DR | 0.846 | 0.90 | 0.80 | 0.84 | 0 | +0.010 [-0.008, +0.034] |
| oct_only | H4a (trained on 3 classes) | 0.850 | 0.89 | 0.82 | 0.84 | 0 | +0.014 [-0.029, +0.062] |
| late_fusion | H3, 6-class prediction | 0.835 | 0.90 | 0.76 | 0.85 | 9 | — |
| late_fusion | H3, restricted to NORMAL/AMD/DR | 0.860 | 0.89 | 0.81 | 0.88 | 0 | +0.025 [+0.003, +0.055] |
| late_fusion | H4a (trained on 3 classes) | 0.857 | 0.89 | 0.84 | 0.84 | 0 | +0.022 [-0.035, +0.084] |
| hier_none | H3, 6-class prediction | 0.879 | 0.93 | 0.87 | 0.83 | 7 | — |
| hier_none | H3, restricted to NORMAL/AMD/DR | 0.904 | 0.92 | 0.90 | 0.89 | 0 | +0.025 [+0.003, +0.053] |
| hier_none | H4a (trained on 3 classes) | 0.875 | 0.91 | 0.86 | 0.85 | 0 | -0.004 [-0.063, +0.053] |
| hier_BCA | H3, 6-class prediction | 0.857 | 0.93 | 0.82 | 0.83 | 10 | — |
| hier_BCA | H3, restricted to NORMAL/AMD/DR | 0.871 | 0.92 | 0.86 | 0.83 | 0 | +0.013 [-0.011, +0.044] |
| hier_BCA | H4a (trained on 3 classes) | 0.929 | 0.94 | 0.94 | 0.91 | 0 | +0.072 [+0.022, +0.128] |