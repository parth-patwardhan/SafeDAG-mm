# Task 1 — Deployable Two-Stage Evaluation: oracle vs CV vs learned

**Plan against predicted neighbour futures; judge collisions against the true futures.**
All numbers computed from `safedag_mm.pt` + the final_mm caches via `evaluate_twostage.py` (selection uses predicted neighbours; scoring uses GT).

> **SELECTION-POLICY NOTE (read me):** the working-tree `select_best_mode` ranks safe+feasible modes by *confidence* (logit) then min-sep. The committed `eval_mm_*.json` used *min-sep first*, which inflated selected-ADE to 5.44 (clean NN) at the SAME collision/feasibility. The oracle column below is recomputed with the CURRENT policy (4.01 clean NN) so it is apples-to-apples with the two-stage columns. Collision/feasibility are policy-invariant.

## Sanity gate: oracle Col_pt <= two-stage Col_pt (per split) — must hold


### NN: nuScenes -> nuScenes

| route | split | stage | Col_pt% | Col_OBB% | feas% | ADE_sel | no-safe-cand% |
|---|---|---|---|---|---|---|---|
| NN | clean | oracle | 0.28 | 4.46 | 99.60 | 4.01 | 4.73 |
| NN | clean | **CV two-stage** ✅ | **11.59** | **21.01** | 99.71 | 3.82 | 2.15 |
| NN | adversarial | oracle | 1.35 | 18.75 | 96.11 | 6.75 | 21.50 |
| NN | adversarial | **CV two-stage** ✅ | **14.64** | **35.55** | 96.76 | 6.67 | 19.50 |
| NN | clean | **learned two-stage** ✅ | **17.65** | **36.17** | 99.75 | 3.92 | 7.27 |
| NN | adversarial | **learned two-stage** ✅ | **33.55** | **60.51** | 96.60 | 6.65 | 23.50 |

*Learned predictor: fallback fraction = 0.00% (0 of 49540 neighbour predictions); re-centring is pure translation so essentially every valid neighbour is predicted.*

### NC: nuScenes -> Challenger

| route | split | stage | Col_pt% | Col_OBB% | feas% | ADE_sel | no-safe-cand% |
|---|---|---|---|---|---|---|---|
| NC | clean | oracle | 0.38 | 5.59 | 99.62 | 3.85 | 5.91 |
| NC | clean | **CV two-stage** ✅ | **14.39** | **27.53** | 99.69 | 3.78 | 4.09 |
| NC | adversarial | oracle | 3.13 | 23.51 | 95.92 | 5.92 | 25.08 |
| NC | adversarial | **CV two-stage** ✅ | **26.96** | **44.51** | 96.87 | 5.52 | 19.44 |

### CC: Challenger -> Challenger

| route | split | stage | Col_pt% | Col_OBB% | feas% | ADE_sel | no-safe-cand% |
|---|---|---|---|---|---|---|---|
| CC | clean | oracle | 0.38 | 7.17 | 99.69 | 4.01 | 7.29 |
| CC | clean | **CV two-stage** ✅ | **13.83** | **26.84** | 99.56 | 3.95 | 4.34 |
| CC | adversarial | oracle | 0.94 | 22.57 | 97.18 | 6.37 | 22.88 |
| CC | adversarial | **CV two-stage** ✅ | **18.18** | **41.07** | 96.24 | 6.09 | 18.18 |

### CN: Challenger -> nuScenes

| route | split | stage | Col_pt% | Col_OBB% | feas% | ADE_sel | no-safe-cand% |
|---|---|---|---|---|---|---|---|
| CN | clean | oracle | 0.17 | 4.45 | 99.72 | 6.29 | 4.61 |
| CN | clean | **CV two-stage** ✅ | **11.32** | **21.59** | 99.82 | 6.13 | 2.28 |
| CN | adversarial | oracle | 1.84 | 15.67 | 95.14 | 7.77 | 19.02 |
| CN | adversarial | **CV two-stage** ✅ | **14.86** | **33.01** | 95.73 | 7.59 | 17.94 |

## Ratio below accuracy-only baselines (point-collision)

| route | split | two-stage Col_pt% (CV) | baseline Col_pt% | ratio (baseline/two-stage) |
|---|---|---|---|---|
| NN | clean | 11.59 | 21.3 | 1.8× |
| NN | adversarial | 14.64 | 70.1 | 4.8× |
| NC | clean | 14.39 | 32.6 | 2.3× |
| NC | adversarial | 26.96 | 70.2 | 2.6× |
| CC | clean | 13.83 | 32.6 | 2.4× |
| CC | adversarial | 18.18 | 70.2 | 3.9× |
| CN | clean | 11.32 | 21.3 | 1.9× |
| CN | adversarial | 14.86 | 70.1 | 4.7× |
