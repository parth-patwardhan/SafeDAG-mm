# SafeDAG-MM: Collision-Aware Trajectory Prediction for Modified Driving Scenarios

Master's thesis, University of Stuttgart, IPVS / ISS.
Author: **Parth Patwardhan** (st188889) — Supervisor: Prof. Dr.-Ing. B. Yang — Advisor: Khaled Sayem.

---

## Overview

This repository contains the full SafeDAG-MM pipeline: a multi-modal trajectory
prediction model with an inference-time safety pipeline (OBB hard projection +
kinematic smoother + feasibility filter) for the autonomous-driving setting,
evaluated on nuScenes and Challenger under both clean and adversarial conditions.

**Core contributions**

1. A map-aware adversarial scenario generator (lane-follow, lane-change,
   template-perturbation).
2. **SafeDAG-MM** — Safety-Aware Dynamic Agent Graph LSTM, multi-modal (K=6),
   trained with GMM-NLL + winner-takes-all + diversity losses.
3. A four-stage inference pipeline that selects the safest *and* kinematically
   feasible mode from the K candidates.

## Final results (SafeDAG-MM, full pipeline)

| Train → Test                  | Split | ADE (m) | FDE (m) | Point-col % | OBB-col % | Feasibility % | Min sep (m) |
|-------------------------------|:-----:|--------:|--------:|------------:|----------:|--------------:|------------:|
| nuScenes → nuScenes           | clean | 5.44    | 12.37   | **0.28**    | 4.46      | **99.60**     | 1.57        |
| nuScenes → nuScenes           | adv   | 7.94    | 17.89   | **1.35**    | 18.75     | **96.11**     | 0.90        |
| nuScenes → Challenger         | clean | 4.81    | 10.91   | **0.38**    | 5.59      | **99.62**     | 2.02        |
| nuScenes → Challenger         | adv   | 7.17    | 16.43   | 3.13        | 23.51     | **95.92**     | 1.62        |
| Challenger → Challenger       | clean | 4.74    | 10.41   | **0.38**    | 7.17      | **99.69**     | 1.99        |
| Challenger → Challenger       | adv   | 7.07    | 15.86   | **0.94**    | 22.57     | **97.18**     | 1.89        |
| Challenger → nuScenes         | clean | 6.86    | 15.04   | **0.17**    | 4.45      | **99.72**     | 1.54        |
| Challenger → nuScenes         | adv   | 8.42    | 18.37   | 1.84        | 15.67     | **95.14**     | 0.61        |

Headline: collision rate ≤ 3.13 % and feasibility ≥ 95.14 % across every
condition.

## Repository layout

```
src/
  models/
    safe_dag_mm.py         multi-modal K=6 (final model)
    safe_dag_lstm.py       v1 single-modal (reference)
    lstm_predictor.py      baseline LSTM
    dynamic_aware_calstm.py CA-LSTM baseline
    trajectronpp.py        Trajectron++ baseline (from scratch)
    qcnet.py               QCNet baseline (from scratch)
  safety/
    hard_safety_v2.py      OBB-aware projection (radius 4.0 m)
    kinematic_smoother.py  control-clipping post-processor
  training/
    train_final.py         single-modal full pipeline
    train_safedag_mm.py    multi-modal (K=6) training
  evaluation/
    evaluate_safedag_mm.py final eval with feasibility filter
    feasibility_check.py   speed-gated kinematic checker
  visualization/
    videos_final_mm.py     SafeDAG-MM video pipeline
    render_scene_figures.py 600-DPI single-frame figures
jobs/
  3[0-9]_*.sh, 4[0-9]_*.sh, 5[0-9]_*.sh   active sbatch scripts
results/
  eval_mm_{NN,NC,CC,CN}.json   final 4-way matrix
  feasibility_*.json           pipeline-stage feasibility
archive/legacy_phases/         Phase 6–11 superseded files
```

## Reproduction

Tested on University of Stuttgart GPU cluster (GTX 1080 Ti, Slurm, Python 3.12).

```bash
# 0. Environment
source env/bin/activate

# 1. Generate adversarial caches from scratch (~4–6 h)
sbatch jobs/40_regen.sh

# 2. Train SafeDAG-MM on both datasets (~30 min total with early stopping)
sbatch jobs/41_train_mm.sh

# 3. Run the full 4-way evaluation matrix (~2 h)
sbatch jobs/42_eval_mm.sh

# 4. Optional: generate videos and high-DPI scene figures
sbatch jobs/45_mm_videos.sh
sbatch jobs/50_render_scene_figs.sh
```

Pipelines and code paths assume the working tree `/no_backups/d1551/d1551/`.
Data roots: `/data/public/Nuscenes/v1.0-trainval` and
`/data/public/Challenger/data/advnusc`.

## Hard rules (do not change)

- `apply_safety=False` during training, `True` only at inference.
- Loss weights: λ_col=0.15, λ_road=0.05, λ_smooth=0.05.
- OBB safety radius = 4.0 m.
- Kinematic checker is speed-gated (skip yaw/a_lat when speed < 0.5 m/s).
- DataLoader `num_workers=0` on this cluster (CUDA fork issue).
- nuScenes dataroot must point to `v1.0-trainval/` directly, not its parent.

## License & academic note

This is a thesis repository. Data is not redistributed (nuScenes and Challenger
are licensed separately). Cite the thesis when using SafeDAG-MM.

