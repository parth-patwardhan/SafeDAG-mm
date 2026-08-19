# Confidence-first re-eval — verification & aligned tables

**Active selector:** confidence-first `(safe_pt, safe_obb, feasible, logit, min_sep)` in both `evaluate_safedag_mm.py` and `ablate_pipeline.py`.

## GATES: ALL PASS ✅

| gate | result | detail |
|---|---|---|
| NN clean Col_pt invariant | PASS ✅ | cf=0.281 committed=0.281 d=+0.000 |
| NN clean Col_OBB invariant | PASS ✅ | cf=4.463 committed=4.463 d=+0.000 |
| NN clean feas invariant | PASS ✅ | cf=99.600 committed=99.600 d=+0.000 |
| NN clean ADE dropped | PASS ✅ | 5.44->4.01 |
| NN adversarial Col_pt invariant | PASS ✅ | cf=1.351 committed=1.351 d=+0.000 |
| NN adversarial Col_OBB invariant | PASS ✅ | cf=18.747 committed=18.747 d=+0.000 |
| NN adversarial feas invariant | PASS ✅ | cf=96.110 committed=96.110 d=+0.000 |
| NN adversarial ADE dropped | PASS ✅ | 7.94->6.75 |
| NC clean Col_pt invariant | PASS ✅ | cf=0.377 committed=0.377 d=+0.000 |
| NC clean Col_OBB invariant | PASS ✅ | cf=5.594 committed=5.594 d=+0.000 |
| NC clean feas invariant | PASS ✅ | cf=99.623 committed=99.623 d=+0.000 |
| NC adversarial Col_pt invariant | PASS ✅ | cf=3.135 committed=3.135 d=+0.000 |
| NC adversarial Col_OBB invariant | PASS ✅ | cf=23.511 committed=23.511 d=+0.000 |
| NC adversarial feas invariant | PASS ✅ | cf=95.925 committed=95.925 d=+0.000 |
| CC clean Col_pt invariant | PASS ✅ | cf=0.377 committed=0.377 d=+0.000 |
| CC clean Col_OBB invariant | PASS ✅ | cf=7.165 committed=7.165 d=+0.000 |
| CC clean feas invariant | PASS ✅ | cf=99.686 committed=99.686 d=+0.000 |
| CC adversarial Col_pt invariant | PASS ✅ | cf=0.940 committed=0.940 d=+0.000 |
| CC adversarial Col_OBB invariant | PASS ✅ | cf=22.571 committed=22.571 d=+0.000 |
| CC adversarial feas invariant | PASS ✅ | cf=97.179 committed=97.179 d=+0.000 |
| CN clean Col_pt invariant | PASS ✅ | cf=0.173 committed=0.173 d=+0.000 |
| CN clean Col_OBB invariant | PASS ✅ | cf=4.452 committed=4.452 d=+0.000 |
| CN clean feas invariant | PASS ✅ | cf=99.719 committed=99.719 d=+0.000 |
| CN adversarial Col_pt invariant | PASS ✅ | cf=1.837 committed=1.837 d=+0.000 |
| CN adversarial Col_OBB invariant | PASS ✅ | cf=15.667 committed=15.667 d=+0.000 |
| CN adversarial feas invariant | PASS ✅ | cf=95.138 committed=95.138 d=+0.000 |
| ablation[model_only] pt invariant | PASS ✅ | cf=52.33 committed=52.33 |
| ablation[model_only] fe invariant | PASS ✅ | cf=74.77 committed=74.77 |
| ablation[soft_safety] pt invariant | PASS ✅ | cf=52.33 committed=52.33 |
| ablation[soft_safety] fe invariant | PASS ✅ | cf=74.77 committed=74.77 |
| ablation[proj_only] pt invariant | PASS ✅ | cf=2.25 committed=2.25 |
| ablation[proj_only] fe invariant | PASS ✅ | cf=41.64 committed=41.64 |
| ablation[proj_smooth] pt invariant | PASS ✅ | cf=15.47 committed=15.47 |
| ablation[proj_smooth] fe invariant | PASS ✅ | cf=93.13 committed=93.13 |
| ablation[full] pt invariant | PASS ✅ | cf=1.06 committed=1.06 |
| ablation[full] fe invariant | PASS ✅ | cf=97.87 committed=97.87 |

## Tables 5.1 / 5.2 — per condition (NEW confidence-first; OLD ADE/FDE beside)

| route | split | ADE_new | (ADE_old) | FDE_new | (FDE_old) | Col_pt% | Col_OBB% | feas% | MinSep_new | minADE6 | top1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NN (nuS->nuS) | clean | **4.01** | 5.44 | 8.87 | 12.37 | 0.28 | 4.46 | 99.60 | 6.10 | 1.31 | 3.25 |
| NN (nuS->nuS) | adversarial | **6.75** | 7.94 | 14.96 | 17.89 | 1.35 | 18.75 | 96.11 | 3.97 | 2.31 | 4.16 |
| NC (nuS->Chl) | clean | **3.85** | 4.81 | 8.64 | 10.91 | 0.38 | 5.59 | 99.62 | 5.50 | 1.32 | 3.41 |
| NC (nuS->Chl) | adversarial | **5.92** | 7.17 | 13.78 | 16.43 | 3.13 | 23.51 | 95.92 | 3.65 | 1.14 | 3.16 |
| CC (Chl->Chl) | clean | **4.01** | 4.74 | 8.70 | 10.41 | 0.38 | 7.17 | 99.69 | 5.56 | 1.07 | 3.51 |
| CC (Chl->Chl) | adversarial | **6.37** | 7.07 | 14.68 | 15.86 | 0.94 | 22.57 | 97.18 | 3.89 | 1.79 | 4.68 |
| CN (Chl->nuS) | clean | **6.29** | 6.86 | 13.67 | 15.04 | 0.17 | 4.45 | 99.72 | 5.95 | 3.59 | 5.90 |
| CN (Chl->nuS) | adversarial | **7.77** | 8.42 | 16.87 | 18.37 | 1.84 | 15.67 | 95.14 | 4.13 | 3.58 | 6.06 |

## Table 6.1 — ablation (averaged over 8 conditions, confidence-first)

| variant | ADE | FDE | Col_pt% | Col_OBB% | feas% |
|---|---|---|---|---|---|
| model_only | 4.26 | 9.78 | 52.33 | 74.04 | 74.77 |
| soft_safety | 4.26 | 9.78 | 52.33 | 74.04 | 74.77 |
| proj_only | 4.59 | 9.98 | 2.25 | 37.49 | 41.64 |
| proj_smooth | 5.50 | 12.17 | 15.47 | 38.24 | 93.13 |
| full | 5.62 | 12.52 | 1.06 | 12.77 | 97.87 |

## Table A.1 — per-split NN (confidence-first), all stages

| split | variant | ADE | FDE | Col_pt% | Col_OBB% | feas% |
|---|---|---|---|---|---|---|
| NN_clean | model_only | 3.25 | 7.51 | 26.44 | 55.12 | 86.89 |
| NN_clean | soft_safety | 3.25 | 7.51 | 26.44 | 55.12 | 86.89 |
| NN_clean | proj_only | 3.54 | 7.77 | 1.37 | 17.48 | 72.87 |
| NN_clean | proj_smooth | 4.01 | 8.83 | 5.48 | 18.13 | 98.28 |
| NN_clean | full | 4.01 | 8.87 | 0.28 | 4.46 | 99.60 |
| NN_adv | model_only | 4.16 | 9.59 | 76.77 | 87.52 | 83.36 |
| NN_adv | soft_safety | 4.16 | 9.59 | 76.77 | 87.52 | 83.36 |
| NN_adv | proj_only | 4.65 | 9.91 | 6.16 | 60.13 | 18.80 |
| NN_adv | proj_smooth | 6.10 | 13.34 | 28.85 | 59.00 | 88.38 |
| NN_adv | full | 6.75 | 14.96 | 1.35 | 18.75 | 96.11 |
