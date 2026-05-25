# SafeDAG-MM
### Collision-Aware Trajectory Prediction for Modified Driving Scenarios

> A multi-modal trajectory predictor with an inference-time safety pipeline that produces **safe and kinematically feasible** ego trajectories — even when the scene contains an adversarial agent trying to cause a collision.

**Master's Thesis · University of Stuttgart · IPVS / ISS**
Author: **Parth Patwardhan** (st188889)
Supervisor: Prof. Dr.-Ing. Bin Yang · Advisor: Khaled Sayem
Submission: April 2026

---

## Headline results

Evaluated on the full nuScenes (9 254 samples) and Challenger (1 591 samples) datasets, with clean and adversarial splits, both same-domain and cross-domain.

| Train → Test                  | Split | ADE (m) | FDE (m) | Collision % | **Feasibility %** | Min separation (m) |
|-------------------------------|:-----:|--------:|--------:|------------:|-----------------:|------------------:|
| nuScenes → nuScenes           | clean | 5.44    | 12.37   | 0.28        | **99.60**        | 1.57              |
| nuScenes → nuScenes           | adv   | 7.94    | 17.89   | 1.35        | **96.11**        | 0.90              |
| nuScenes → Challenger         | clean | 4.81    | 10.91   | 0.38        | **99.62**        | 2.02              |
| nuScenes → Challenger         | adv   | 7.17    | 16.43   | 3.13        | **95.92**        | 1.62              |
| Challenger → Challenger       | clean | 4.74    | 10.41   | 0.38        | **99.69**        | 1.99              |
| Challenger → Challenger       | adv   | 7.07    | 15.86   | 0.94        | **97.18**        | 1.89              |
| Challenger → nuScenes         | clean | 6.86    | 15.04   | 0.17        | **99.72**        | 1.54              |
| Challenger → nuScenes         | adv   | 8.42    | 18.37   | 1.84        | **95.14**        | 0.61              |

**Take-away:** collision rate stays ≤ 3.13 % and kinematic feasibility ≥ 95.14 % across *every* condition, including cross-dataset adversarial.

---

## What this work contributes

### 1. A map-aware adversarial scenario generator
Three orthogonal attack types built on top of nuScenes maps:
- **Lane-follow** — adversary parks on the ego's lane.
- **Lane-change** — adversary cuts across into the ego's lane during the prediction horizon.
- **Template-perturbation** — an existing real neighbour's trajectory is perturbed to create a near-miss.

Implementation: [`src/adversarial/lane_adversarial.py`](src/adversarial/lane_adversarial.py)

### 2. SafeDAG-MM — Safety-Aware Dynamic Agent Graph LSTM, multi-modal
Encoder–decoder model with K = 6 candidate trajectories per scene, 913 K parameters.
- Ego + neighbour LSTM encoders with shared weights
- Provenance embedding distinguishes original vs adversarial agents
- Multi-head Graph Attention Network for social interaction
- Road-boundary encoder via attention-pooled MLP
- **K = 6 learned mode embeddings** condition a shared LSTM decoder, called K times
- **Trained with GMM-NLL + winner-takes-all MSE + diversity + safety auxiliaries**

Implementation: [`src/models/safe_dag_mm.py`](src/models/safe_dag_mm.py)

### 3. Inference-time safety pipeline
Four stages applied to each of the K candidates, then the best one is selected:

```
SafeDAG-MM (K = 6) ──► OBB hard safety projection ──► Kinematic smoother ──► Feasibility filter
       │                  (radius 4.0 m)                (yaw / accel /          (picks safest +
       │                                                 jerk clipping)          most feasible mode)
       │
       └──► outputs 6 candidate trajectories + 6 mode-confidence logits
```

- **OBB hard safety projection** — Shapely-based oriented-bounding-box collision check with iterative lateral push; falls back to SAT when polygons are degenerate. Sized to head-to-tail nuScenes vehicles (4.5 m × 2.0 m).
  Implementation: [`src/safety/hard_safety_v2.py`](src/safety/hard_safety_v2.py)

- **Kinematic smoother** — control-clipping post-processor. Re-integrates the trajectory under yaw rate ≤ 0.8 rad/s, longitudinal accel ≤ 8 m/s², lateral accel ≤ 5 m/s², jerk ≤ 10 m/s³. Adds moving-average jerk smoothing.
  Implementation: [`src/safety/kinematic_smoother.py`](src/safety/kinematic_smoother.py)

- **Feasibility filter** — scores each candidate by `(collision_free) · (feasible) · (min_separation) · (mode_logit)` and selects the winner.
  Implementation: [`src/evaluation/evaluate_safedag_mm.py`](src/evaluation/evaluate_safedag_mm.py)

### 4. A five-model fairness benchmark
SafeDAG-MM is compared head-to-head with **LSTM**, **CA-LSTM**, **Trajectron++**, and **QCNet**, all trained from scratch on the same data (no pretrained checkpoints) — see `src/models/`.

---

## Repository layout

```text
src/
├── models/
│   ├── safe_dag_mm.py             ← FINAL model (K = 6 multi-modal)
│   ├── safe_dag_lstm.py           ← v1 single-modal (reference)
│   ├── lstm_predictor.py          ← baseline LSTM
│   ├── dynamic_aware_calstm.py    ← CA-LSTM baseline
│   ├── trajectronpp.py            ← Trajectron++ baseline (from scratch)
│   └── qcnet.py                   ← QCNet baseline (from scratch)
├── safety/
│   ├── hard_safety_v2.py          ← OBB projection
│   ├── kinematic_smoother.py      ← control-clipping post-processor
│   └── hard_safety.py             ← v1, kept for narrative
├── training/
│   ├── train_safedag_mm.py        ← FINAL training script
│   └── train_final.py             ← original single-modal pipeline
├── evaluation/
│   ├── evaluate_safedag_mm.py     ← FINAL evaluation with filter
│   ├── feasibility_check.py       ← speed-gated kinematic checker
│   └── evaluate_hard_safety_v2.py ← OBB collision metric
└── visualization/
    ├── videos_final_mm.py         ← FINAL video pipeline (K = 6 + filter)
    ├── videos_final_v2.py         ← v1 pipeline (single-modal)
    └── render_scene_figures.py    ← 600-DPI single-frame figures

jobs/                              ← active sbatch scripts (numbered 33–50)
results/                           ← evaluation JSONs (eval_mm_*.json, feasibility_*.json)
outputs/thesis_figures/            ← cherry-picked PNGs included in the thesis
archive/legacy_phases/             ← Phase 6–11 superseded files (preserved for history)
```

---

## Reproduction

Run from the cluster working tree `/no_backups/d1551/d1551/`. Tested on the University of Stuttgart GPU cluster (Slurm, GTX 1080 Ti, Python 3.12).

```bash
# 0. Environment
source env/bin/activate

# 1. Regenerate adversarial caches from scratch (~5 h)
sbatch jobs/40_regen.sh

# 2. Train SafeDAG-MM on both datasets (~30 min total with early stopping)
sbatch jobs/41_train_mm.sh

# 3. Full 4-way cross-dataset evaluation matrix (~2 h)
sbatch jobs/42_eval_mm.sh

# 4. Optional: videos and high-DPI scene figures
sbatch jobs/45_mm_videos.sh
sbatch jobs/50_render_scene_figs.sh
```

### Data
- **nuScenes** v1.0-trainval at `/data/public/Nuscenes/v1.0-trainval`
  (dataroot must point at `v1.0-trainval/` directly — not its parent).
- **Challenger** at `/data/public/Challenger/data/advnusc`.

### Outputs
| Step                   | Produces                                                                                          |
|------------------------|---------------------------------------------------------------------------------------------------|
| `40_regen.sh`          | `data/adversarial_cache/final_mm_{nuscenes,challenger}/{base_with_road,adv_train,adv_val}.pkl`     |
| `41_train_mm.sh`       | `checkpoints/final_mm_{nuscenes,challenger}/safedag_mm.pt`                                         |
| `42_eval_mm.sh`        | `results/eval_mm_{NN,NC,CC,CN}.json` (the 4-way matrix above)                                      |
| `45_mm_videos.sh`      | 15 MP4s in `outputs/thesis_figures/final_safedag_mm_videos/`                                      |
| `50_render_scene_figs` | 5 PNGs at 600 DPI in `outputs/thesis_figures/05_qualitative_scenes/`                              |

---

## Pipeline component ablation (nuScenes clean)

| Pipeline                            | Collision % | Feasibility % |
|-------------------------------------|------------:|--------------:|
| Model only                          | 14.8        | 2.9           |
| + Soft safety loss only             | 5.0         | 3.0           |
| + OBB hard projection               | 0.4         | 19.4          |
| + Kinematic smoother                | 0.4         | 97.6          |
| **Full pipeline (K = 6 + filter)**  | **0.3**     | **99.6**      |

Each component contributes independently. The kinematic smoother is what turns "safe but jerky" trajectories into "safe and physically realistic" ones.

---

## Hard rules (locked in; do not change)

These are non-obvious lessons learned during development. Changing them breaks something:

- `apply_safety=False` during training, `True` only at inference.
- Loss weights: `λ_col = 0.15`, `λ_road = 0.05`, `λ_smooth = 0.05`.
- OBB safety radius = **4.0 m** (sum of half-lengths of two head-to-tail nuScenes vehicles).
- Kinematic feasibility checker is speed-gated: skip yaw / lateral-accel checks when speed < 0.5 m/s (otherwise stationary samples give `arctan2(0, 0)` artefacts of 2π rad/s).
- DataLoader `num_workers = 0` on this cluster (CUDA fork issue with PyTorch 2.7).
- Remove `verbose=True` from `ReduceLROnPlateau` (PyTorch 2.7 incompatibility).
- nuScenes dataroot must point at `v1.0-trainval/` directly, not its parent.

---

## Citation

```bibtex
@mastersthesis{patwardhan2026safedag,
  title  = {Collision-Aware Trajectory Prediction for Modified Driving Scenarios},
  author = {Parth Patwardhan},
  school = {University of Stuttgart, Institute for Signal Processing and System Theory (ISS)},
  year   = {2026},
  type   = {Master's Thesis},
  note   = {SafeDAG-MM: multi-modal trajectory predictor with OBB safety projection,
            kinematic smoothing, and feasibility filtering.}
}
```

---

## Acknowledgements

This thesis was supervised by **Prof. Dr.-Ing. Bin Yang** and advised by **Khaled Sayem** (ISS, University of Stuttgart). It builds on prior work in trajectory prediction (Trajectron++, QCNet, MultiPath), adversarial scenario generation (CAT, Challenger), and safe motion planning. nuScenes and Challenger datasets are licensed by their respective providers and not redistributed in this repository.

---

## License

Code in this repository is released under the MIT license. Datasets retain their original licensing terms.
