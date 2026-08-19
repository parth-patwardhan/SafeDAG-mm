# SafeDAG-MM

**Collision-Aware Trajectory Prediction for Modified Driving Scenarios**

A multi-modal trajectory predictor with an inference-time safety pipeline that produces safe and
kinematically feasible ego trajectories, even when the scene contains an adversarial agent trying
to cause a collision.

Master's Thesis D1551 · University of Stuttgart · Institute for Signal Processing and System Theory (ISS)
Author: Parth Patwardhan (st188889) · Supervisor: Prof. Dr.-Ing. B. Yang · Advisor: Khaled Sayem
Submitted: 31 May 2026 · Defended: 09 July 2026

---

## Scope of the system

This is a **scenario-generation and evaluation system**, not a deployment-ready predictor. It takes
recorded nuScenes BEV scenes, injects adversarial agents with a rule-based generator, and uses a
privileged model (ground-truth neighbour futures available at inference) to return a safe, feasible
ego trajectory. The privileged setting is intentional: the purpose is to produce training and
simulation material, and to measure how much safety headroom the pipeline actually has. A
deployable two-stage variant, which plans against *predicted* neighbour futures, is reported
separately in the two-stage section below.

---

## Headline results

Full pipeline, confidence-first mode selection. nuScenes: 9 254 clean / 1 851 adversarial samples.
Adv-nuSc (Challenger): 1 591 clean / 319 adversarial samples.

| Train → Test | Split | ADE (m) | FDE (m) | Col_pt (%) | Col_OBB (%) | Feas (%) | MinSep (m) |
|---|---|---|---|---|---|---|---|
| nuScenes → nuScenes | clean | 4.01 | 8.87 | 0.28 | 4.46 | 99.60 | 6.10 |
| nuScenes → nuScenes | adv | 6.75 | 14.96 | 1.35 | 18.75 | 96.11 | 3.97 |
| nuScenes → Challenger | clean | 3.85 | 8.64 | 0.38 | 5.59 | 99.62 | 5.50 |
| nuScenes → Challenger | adv | 5.92 | 13.78 | 3.13 | 23.51 | 95.92 | 3.65 |
| Challenger → Challenger | clean | 4.01 | 8.70 | 0.38 | 7.17 | 99.69 | 5.56 |
| Challenger → Challenger | adv | 6.37 | 14.68 | 0.94 | 22.57 | 97.18 | 3.89 |
| Challenger → nuScenes | clean | 6.29 | 13.67 | 0.17 | 4.45 | 99.72 | 5.95 |
| Challenger → nuScenes | adv | 7.77 | 16.87 | 1.84 | 15.67 | 95.14 | 4.13 |

`Col_pt` is the point-distance collision rate (2.5 m centre-to-centre); `Col_OBB` is the stricter
oriented-bounding-box overlap rate (4.0 m safety radius); `Feas` is kinematic feasibility;
`MinSep` is the mean minimum centre-to-centre separation.

Point-distance collision stays at or below 3.13 % and feasibility at or above 95.14 % in every
condition, including cross-dataset adversarial.

Seed stability (seeds 42 / 43 / 44, nuScenes clean): ADE 4.022 ± 0.028 m.
Source: `results/seed_stats_mm.json`.

### A note on the selection policy

Two mode-selection policies appear in the results history. The **confidence-first** policy —
rank safe and feasible candidates by mixture logit, then by minimum separation — is the one used
throughout the final thesis, and the one reported above. An earlier **min-separation-first**
policy is preserved in the original `results/eval_mm_{NN,NC,CC,CN}.json` files; it reports the
same collision and feasibility numbers (these are policy-invariant) but a higher selected ADE
(5.44 m instead of 4.01 m on nuScenes clean), because it prefers the most cautious mode over the
most likely safe one.

**Authoritative files are `results/v2_1pt0/eval_mm_*_cf.json`.** The older files are kept for
provenance and should not be used for reporting.

---

## Comparison against baselines

All five models trained from scratch on identical splits, no pretrained checkpoints, single
GTX 1080 Ti. nuScenes, top-1 confidence mode.

| Model | Params | ADE clean | FDE clean | Col_pt clean | ADE adv | FDE adv | Col_pt adv |
|---|---|---|---|---|---|---|---|
| Baseline LSTM | 407 746 | 3.70 | 8.83 | 21.34 % | 3.70 | 8.83 | 70.12 % |
| CA-LSTM | 706 242 | 4.01 | 9.79 | 21.88 % | 3.93 | 9.60 | 68.23 % |
| Trajectron++ | 504 099 | 4.90 | 11.65 | 21.77 % | 4.98 | 11.91 | 61.05 % |
| QCNet | 1 007 443 | 5.65 | 12.30 | 21.56 % | 5.64 | 12.30 | 64.99 % |
| **SafeDAG-MM (full pipeline)** | **913 413** | **4.01** | **8.87** | **0.28 %** | **6.75** | **14.96** | **1.35 %** |

The Baseline LSTM has the lowest clean ADE precisely because it ignores neighbours entirely and
therefore cannot be destabilised by an adversarial agent — but for the same reason it collides in
roughly 70 % of adversarial samples. Baseline numbers are from
`results/final_nuscenes_comparison.json` (the `SafeDAG-LSTM` row in that file is a superseded
single-modal model and is not part of the thesis).

---

## Inference latency

Measured end-to-end at batch size 1 on a GTX 1080 Ti (`results/eval_mm_nuscenes_latency.json`):

| Stage | Mean | Median |
|---|---|---|
| Network forward pass | 7.6 ms | 7.5 ms |
| Safety pipeline (OBB + smoother + filter) | 81.8 ms | 77.5 ms |
| **Total per sample** | **89.3 ms** | — |

The Shapely-based OBB projection dominates. The forward pass alone is comfortably real-time; the
geometry stage is the target for any future optimisation.

---

## What this work contributes

### 1. Map-aware adversarial scenario generator

Three orthogonal attack types built on the nuScenes HD map. Deterministic, reproducible,
CPU-only — no gradients, no learned prior.

- **Lane-follow tailgating** — adversary closes from behind at 2–4 m/s², violating safe headway.
- **Lane-change cut-in** — adversary merges into the ego lane over 2–3 s with a raised-cosine
  lateral profile.
- **Template perturbation** — a real neighbour trajectory is speed-scaled and noised into a
  near-miss.

Every waypoint is validated against the driveable-area polygons via Shapely intersection.
Implementation: `src/adversarial/lane_adversarial.py`

### 2. SafeDAG-MM — Safety-Aware Dynamic Agent Graph LSTM, multi-modal

Encoder–decoder with K = 6 candidate trajectories per scene, 913 413 parameters.

- Ego and neighbour LSTM encoders with shared neighbour weights
- Provenance embedding distinguishing original from adversarial agents
- 4-head Graph Attention Network for social interaction, two layers with a residual connection
- Road-boundary encoder via attention-pooled MLP
- Six learned mode embeddings conditioning a shared LSTM decoder, called K times
- Trained with GMM-NLL + winner-takes-all MSE + diversity, plus soft safety regularisers

Implementation: `src/models/safe_dag_mm.py`

### 3. Inference-time safety pipeline

```
SafeDAG-MM (K=6) ──► OBB hard projection ──► Kinematic smoother ──► Feasibility filter
       │               (radius 4.0 m)          (yaw / accel /        (picks the safest
       │                                        jerk clipping)        feasible mode)
       └──► 6 candidate trajectories + 6 mode-confidence logits
```

- **OBB hard projection** — Shapely oriented-bounding-box check with iterative lateral push, SAT
  fallback for degenerate polygons. Boxes sized 4.5 m × 2.0 m (nuScenes median car).
  `src/safety/hard_safety_v2.py`
- **Kinematic smoother** — re-integrates the trajectory under yaw rate ≤ 0.8 rad/s, longitudinal
  accel ≤ 8 m/s², lateral accel ≤ 5 m/s², jerk ≤ 10 m/s³, with moving-average jerk smoothing.
  `src/safety/kinematic_smoother.py`
- **Feasibility filter** — ranks the K candidates by (collision-free, feasible, mode logit,
  minimum separation) and returns the winner. `src/evaluation/evaluate_safedag_mm.py`

### 4. Five-model safety benchmark

SafeDAG-MM against LSTM, CA-LSTM, Trajectron++ and QCNet, all trained from scratch on the same
data. Introduces the OBB collision rate and kinematic feasibility as joint reporting metrics.

---

## Pipeline component ablation

Averaged over all eight evaluation conditions (`results/v2_1pt0/ablation_cf.json`):

| Variant | ADE (m) | FDE (m) | Col_pt (%) | Col_OBB (%) | Feas (%) |
|---|---|---|---|---|---|
| Model only (top-1) | 4.26 | 9.78 | 52.33 | 74.04 | 74.77 |
| + OBB hard projection | 4.59 | 9.98 | 2.25 | 37.49 | 41.64 |
| + Kinematic smoother | 5.50 | 12.17 | 15.47 | 38.24 | 93.13 |
| Full (K = 6 + filter) | 5.62 | 12.52 | 1.06 | 12.77 | 97.87 |

On nuScenes clean alone:

| Variant | ADE (m) | FDE (m) | Col_pt (%) | Col_OBB (%) | Feas (%) |
|---|---|---|---|---|---|
| Model only | 3.25 | 7.51 | 26.44 | 55.12 | 86.89 |
| + OBB hard projection | 3.54 | 7.77 | 1.37 | 17.48 | 72.87 |
| + Kinematic smoother | 4.01 | 8.83 | 5.48 | 18.13 | 98.28 |
| Full (K = 6 + filter) | 4.01 | 8.87 | 0.28 | 4.46 | 99.60 |

The smoother is what makes the trajectories physically realisable, but re-integration moves
waypoints and re-introduces collisions (1.37 % → 5.48 % on nuScenes clean). The K = 6 feasibility
filter is what recovers safety afterwards. Neither stage is sufficient alone.

A soft-safety-loss row was measured and is identical to the model-only row at every condition —
the loss weights (0.15 / 0.05 / 0.05) are too small to move the aggregate. It is omitted here
and in the thesis for that reason.

---

## Deployable two-stage evaluation

The main results assume privileged access to true neighbour futures. The two-stage variant drops
that assumption: neighbour futures are *predicted*, the ego mode is selected against those
predictions, and collisions are then scored against the *true* futures. nuScenes → nuScenes:

| Stage | Split | Col_pt (%) | Col_OBB (%) | Feas (%) | ADE (m) |
|---|---|---|---|---|---|
| Oracle (privileged) | clean | 0.28 | 4.46 | 99.60 | 4.01 |
| Constant-velocity two-stage | clean | 11.59 | 21.01 | 99.71 | 3.82 |
| Learned two-stage | clean | 17.65 | 36.17 | 99.75 | 3.92 |
| Oracle (privileged) | adv | 1.35 | 18.75 | 96.11 | 6.75 |
| Constant-velocity two-stage | adv | 14.64 | 35.55 | 96.76 | 6.67 |
| Learned two-stage | adv | 33.55 | 60.51 | 96.60 | 6.65 |

Safety degrades substantially without privileged futures, as expected. The two-stage collision
rates nevertheless remain roughly 2–5× below the baselines under adversarial conditions
(61–70 %), and feasibility is unaffected because the smoother does not depend on neighbour
information. Source: `results/twostage_*.json`, `evaluate_twostage.py`.

---

## Repository layout

```
src/
├── models/
│   ├── safe_dag_mm.py             ← final model (K = 6 multi-modal, 913 413 params)
│   ├── safe_dag_lstm.py           ← v1 single-modal, superseded, kept for narrative
│   ├── lstm_predictor.py          ← baseline LSTM
│   ├── dynamic_aware_calstm.py    ← CA-LSTM baseline
│   ├── trajectronpp.py            ← Trajectron++ baseline (from scratch)
│   └── qcnet.py                   ← QCNet baseline (from scratch)
├── adversarial/
│   └── lane_adversarial.py        ← rule-based scenario generator
├── safety/
│   ├── hard_safety_v2.py          ← OBB projection
│   ├── kinematic_smoother.py      ← control-clipping post-processor
│   └── hard_safety.py             ← v1
├── training/
│   ├── train_safedag_mm.py        ← final training script
│   └── train_final.py             ← original single-modal pipeline
├── evaluation/
│   ├── evaluate_safedag_mm.py     ← final evaluation with feasibility filter
│   ├── evaluate_twostage.py       ← deployable two-stage evaluation
│   ├── feasibility_check.py       ← speed-gated kinematic checker
│   └── ablate_pipeline.py         ← pipeline component ablation
└── visualization/
    ├── videos_final_mm.py         ← video pipeline (K = 6 + filter)
    └── render_scene_figures.py    ← 600-DPI single-frame figures

jobs/                              ← sbatch scripts
results/
├── v2_1pt0/                       ← AUTHORITATIVE confidence-first results
│   ├── eval_mm_{NN,NC,CC,CN}_cf.json
│   └── ablation_cf.json
├── eval_mm_{NN,NC,CC,CN}.json     ← superseded min-sep-first selector
├── eval_mm_nuscenes_latency.json
├── final_nuscenes_comparison.json ← baselines
├── seed_stats_mm.json
└── twostage_*.json
outputs/thesis_figures/            ← figures used in the thesis
thesis/                            ← final PDF and LaTeX source
presentation/                      ← defence deck and videos
archive/legacy_phases/             ← Phase 6–11, preserved for history
```

---

## Reproduction

Run from the cluster working tree `/no_backups/d1551/d1551/`. Tested on the University of
Stuttgart GPU cluster (Slurm, GTX 1080 Ti, Python 3.12, PyTorch 2.7).

```bash
# 0. Environment
source env/bin/activate

# 1. Regenerate adversarial caches from scratch (~5 h)
sbatch jobs/40_regen.sh

# 2. Train SafeDAG-MM on both datasets (~30 min with early stopping)
sbatch jobs/41_train_mm.sh

# 3. Full 4-way cross-dataset evaluation matrix (~2 h)
sbatch jobs/42_eval_mm.sh

# 4. Optional: videos and high-DPI scene figures
sbatch jobs/45_mm_videos.sh
sbatch jobs/50_render_scene_figs.sh
```

### Data

- nuScenes v1.0-trainval at `/data/public/Nuscenes/v1.0-trainval`. The dataroot must point at
  `v1.0-trainval/` directly, not its parent.
- Adv-nuSc (Challenger) at `/data/public/Challenger/data/advnusc`.

Neither dataset is redistributed here.

### Outputs

| Step | Produces |
|---|---|
| `40_regen.sh` | `data/adversarial_cache/final_mm_{nuscenes,challenger}/{base_with_road,adv_train,adv_val}.pkl` |
| `41_train_mm.sh` | `checkpoints/final_mm_{nuscenes,challenger}/safedag_mm.pt` |
| `42_eval_mm.sh` | `results/v2_1pt0/eval_mm_{NN,NC,CC,CN}_cf.json` |
| `45_mm_videos.sh` | 15 MP4s in `outputs/thesis_figures/final_safedag_mm_videos/` |
| `50_render_scene_figs.sh` | 5 PNGs at 600 DPI in `outputs/thesis_figures/05_qualitative_scenes/` |

---

## Hard rules (do not change)

These are non-obvious lessons from development. Changing any of them breaks something.

1. `apply_safety=False` during training, `True` only at inference. Applying OBB projection during
   training collapses ADE from ~4 m to ~8 m, because the projection is non-differentiable at
   contact boundaries and the network learns to emit trajectories the projector will fix.
2. Loss weights: `λ_col = 0.15`, `λ_road = 0.05`, `λ_smooth = 0.05`.
3. OBB safety radius = 4.0 m — the sum of the half-lengths of two head-to-tail nuScenes vehicles.
4. The kinematic feasibility checker is speed-gated: skip yaw and lateral-acceleration checks
   below 0.5 m/s, otherwise `arctan2(0, 0)` on stationary samples produces spurious 2π rad/s
   yaw rates.
5. `num_workers = 0` in all DataLoaders on this cluster (CUDA fork issue with PyTorch 2.7).
6. Remove `verbose=True` from `ReduceLROnPlateau` (removed in PyTorch 2.7).
7. nuScenes dataroot points at `v1.0-trainval/` directly.

---

## Known discrepancies

- The trained checkpoint reports 913 413 parameters; the per-module sum in thesis Table 4.1 is
  912 545. The 868-parameter difference comes from buffers not counted per-module and is noted in
  a footnote in the thesis.
- The adversarial split of Adv-nuSc yields 319 samples after filtering to vehicle agents with
  complete history and future; earlier drafts quoted 631 before the completeness filter was
  applied.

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

Supervised by Prof. Dr.-Ing. B. Yang and advised by Khaled Sayem (ISS, University of Stuttgart).
The work builds on prior research in trajectory prediction (Trajectron++, QCNet, MultiPath++),
adversarial scenario generation (STRIVE, KING, CAT, Challenger), and safe motion planning.
The nuScenes and Adv-nuSc datasets are licensed by their respective providers and are not
redistributed here.

## License

Code is released under the MIT license. Datasets retain their original licensing terms.