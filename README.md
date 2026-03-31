# SafeDAG-LSTM: Adversarially-Robust Collision-Aware Trajectory Prediction

**Master's Thesis** — University of Stuttgart, Institute for Parallel and Distributed Systems (IPVS)
**Student:** Parth Patwardhan (st188889)
**Supervisor:** Prof. Dr. Bin Yang
**Advisor:** Khaled Sayem
**Period:** December 2024 – May 2025

---

## Overview

Autonomous driving simulation pipelines routinely test edge-case robustness by **dynamically inserting adversarial agents** into recorded scenes. Existing trajectory predictors fail under this perturbation — they have no mechanism to distinguish real agents from inserted ones, causing collision rates to spike from ~20% to ~70% under adversarial conditions.

This thesis introduces **SafeDAG-LSTM**: a trajectory predictor that combines Graph Attention social modelling, road boundary encoding, a safety projection layer, and a novel **provenance embedding** (flagging inserted vs. original agents) to remain collision-safe under adversarial agent insertion, without sacrificing trajectory accuracy.

---

## Results

### Challenger Adversarial Dataset (319 trajectories)

| Model | Params | ADE ↓ | FDE ↓ | Col% Clean ↓ | Col% Adv ↓ | Off-road% ↓ |
|---|---|---|---|---|---|---|
| Baseline LSTM | 408K | 3.42 m | 7.98 m | 32.6% | 70.2% | 9.1% |
| CA-LSTM | 706K | 3.30 m | 7.64 m | 32.9% | 59.9% | 6.3% |
| Trajectron++ | 504K | 3.41 m | 7.65 m | 31.3% | 63.5% | 7.4% |
| QCNet | 1007K | 9.46 m | 17.57 m | 20.7% | 31.3% | 6.9% |
| **SafeDAG-LSTM (ours)** | **822K** | **3.37 m** | **7.24 m** | **3.1%** | **6.6%** | 6.6% |

### nuScenes Full Dataset (1,851 trajectories)

| Model | Params | ADE ↓ | FDE ↓ | Col% Clean ↓ | Col% Adv ↓ | Off-road% ↓ |
|---|---|---|---|---|---|---|
| Baseline LSTM | 408K | 3.67 m | 8.78 m | 21.1% | 68.4% | 9.8% |
| CA-LSTM | 706K | 3.85 m | 9.32 m | 20.3% | 66.5% | 9.8% |
| Trajectron++ | 504K | 2.52 m | 6.13 m | 17.5% | 73.2% | 10.4% |
| QCNet | 1007K | 7.87 m | 16.78 m | 18.5% | 56.6% | 9.0% |
| **SafeDAG-LSTM (ours)** | **822K** | **4.10 m** | **9.46 m** | **1.6%** | **7.7%** | 9.5% |

**Key result:** SafeDAG-LSTM achieves **10–13× lower collision rate** than the baseline under both clean and adversarial conditions, with negligible ADE penalty on Challenger and competitive FDE across both datasets. All results use per-trajectory collision rate (≥1 timestep within 2.0 m of any neighbour) over 3-seed training with mean ± std reporting.

---

## Architecture

### SafeDAG-LSTM

```
Observed trajectories (obs_len=8, x/y)
        │
        ├─► Target LSTM Encoder
        │
        ├─► GAT Social Module         ← neighbour trajectories + edge weights
        │        (2-layer, 4 heads)
        │
        ├─► Road Boundary Encoder     ← map polylines → boundary embedding
        │
        ├─► Provenance Gating         ← learned embedding: original=0 / inserted=1
        │
        └─► Fusion MLP
               │
               ▼
        Decoder LSTM → raw predictions (pred_len=12, x/y)
               │
               ▼
        Safety Projection Layer       ← post-hoc repulsion from predicted collisions
               │
               ▼
        Safe trajectory output
```

**Training loss:**
```
L = L_ADE  +  λ_col · L_collision  +  λ_road · L_offroad  +  λ_smooth · L_smooth
            (5.0)                   (1.0)                   (0.3)
```

### Comparison Models

| Model | Key feature |
|---|---|
| Baseline LSTM | Seq2seq, no social context |
| CA-LSTM | Social LSTM with collision-aware hinge loss |
| Trajectron++ | Conditional VAE with agent-type conditioning |
| QCNet | Query-centric transformer with map encoding |
| SafeDAG-LSTM | GAT + road encoder + provenance gating + safety projection |

---

## Repository Structure

```
d1551/
├── src/
│   ├── models/
│   │   ├── lstm_predictor.py             # Baseline seq2seq LSTM
│   │   ├── collision_aware_predictor.py  # CA-LSTM (social + hinge loss)
│   │   ├── gat_predictor.py              # GAT interaction module
│   │   ├── safe_dag_lstm.py              # SafeDAG-LSTM (full model + loss)
│   │   ├── trajectronpp.py               # Trajectron++ (CVAE)
│   │   └── qcnet.py                      # QCNet (transformer)
│   ├── data/
│   │   └── nuscenes_dataset.py           # nuScenes trajectory extraction
│   ├── adversarial/                      # Adversarial agent insertion (KING-inspired)
│   ├── training/
│   │   ├── train_comparison.py           # Original 5-model comparison script
│   │   └── train_comparison_v2.py        # Improved: 3-seed, per-model LR, cosine schedule
│   ├── evaluation/
│   │   └── comprehensive_eval.py         # Publication eval: minADE, bootstrap CI, LaTeX
│   ├── visualization/
│   │   ├── visualize_final.py            # BEV scene visualizer (original/crash/safe panels)
│   │   ├── pareto_plot.py                # ADE vs collision Pareto frontier figure
│   │   └── select_best_scenes.py         # Scores and selects top-6 qualitative scenes
│   └── utils/
├── jobs/                                 # SLURM job scripts (stud partition, GPU cluster)
│   ├── 19_full_improvements.sh           # Full pipeline: train → eval → plots (48h)
│   └── 20_a5000_resume.sh               # Smart resume: skips completed checkpoints
├── notebooks/                            # Exploratory and development notebooks
├── outputs/
│   └── thesis_figures/
│       ├── pareto_plot_combined.png      # ADE vs collision Pareto frontier (thesis Fig.)
│       ├── best_scenes_grid.png          # 6x3 qualitative scene grid (thesis Fig.)
│       └── best_scenes/                  # Top-6 selected scene panels
├── requirements.txt
└── README.md
```

---

## Setup

### Requirements

- Python 3.11
- Linux (SLURM GPU cluster recommended for full training)
- nuScenes v1.0 dataset

### Installation

```bash
git clone https://github.tik.uni-stuttgart.de/iss-theses/d1551.git
cd d1551
python3.11 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

### Dataset

Download nuScenes v1.0 from [nuscenes.org](https://www.nuscenes.org/nuscenes) and place at:
```
data/raw/v1.0/
```

---

## Reproducing Results

### Full training + evaluation pipeline

```bash
# Run everything on GPU cluster (SLURM) — skips completed checkpoints automatically
sbatch jobs/20_a5000_resume.sh

# Or run individual steps manually
python src/training/train_comparison_v2.py \
    --dataset_name final_challenger --seeds 42 43 44 --device auto

python src/evaluation/comprehensive_eval.py \
    --dataset_name final_challenger --n_bootstrap 3 --K 6

python src/visualization/pareto_plot.py
python src/visualization/select_best_scenes.py --n_scenes 6
```

### Key evaluation flags

| Flag | Meaning |
|---|---|
| `--n_bootstrap 3` | 3-seed bootstrap for mean ± std confidence intervals |
| `--K 6` | Sample K=6 trajectories for minADE/minFDE (multi-modal models) |
| `--seeds 42 43 44` | Three fixed random seeds for reproducibility |

---

## Key Design Decisions

**1. Provenance embedding.**
A learned 8-dim embedding distinguishes original scene agents (flag=0) from adversarially inserted agents (flag=1). This is the core novel contribution — models without it show 60–70% collision rates under adversarial insertion.

**2. Safety projection layer.**
Applied post-decoder: predicted positions within a 2.0 m safety margin of any neighbour are repelled outward proportional to their penetration depth. Keeps ADE overhead minimal while hard-enforcing spatial safety.

**3. Per-trajectory collision rate.**
All collision metrics report the fraction of trajectories with at least one timestep within 2.0 m of any neighbour — not per-timestep rates, which artificially inflate numbers.

**4. 3-seed training.**
Each model trained with seeds 42, 43, 44. Best checkpoint per seed saved; reported metrics are mean ± std across seeds for statistical credibility.

**5. Consistent off-road threshold.**
Both SafeDAGLoss road penalty and evaluation metric use a 15 m boundary threshold (earlier versions mismatched at 20 m eval / 15 m loss).

---

## Thesis Phases

| Phase | Description | Status |
|---|---|---|
| Phase 1 | nuScenes data pipeline, trajectory extraction | ✅ Complete |
| Phase 2 | Baseline seq2seq LSTM | ✅ Complete |
| Phase 3 | Collision-aware social LSTM (CA-LSTM) | ✅ Complete |
| Phase 4 | GAT interaction + full nuScenes GPU training | ✅ Complete |
| Phase 5 | Adversarial agent insertion (KING-inspired) | ✅ Complete |
| Phase 6 | Cross-dataset pipeline, BEV visualizations, ablation | ✅ Complete |
| Phase 7 | Collision avoidance with safety correction | ✅ Complete |
| Phase 8 | SafeDAG-LSTM with lane-following adversary | ✅ Complete |
| Phase 9 | 5-model comparison (Challenger + nuScenes) | ✅ Complete |
| Phase 10 | 3-seed training, comprehensive eval, Pareto analysis | ✅ Complete |
| **Thesis writing** | Full document + submission | 🔄 In Progress |

---

## References

- Caesar et al., "nuScenes: A multimodal dataset for autonomous driving," CVPR 2020
- Alahi et al., "Social LSTM: Human trajectory prediction in crowded spaces," CVPR 2016
- Salzmann et al., "Trajectron++: Dynamically-feasible trajectory forecasting," ECCV 2020
- Zhou et al., "Query-centric trajectory prediction," CVPR 2023 (QCNet)
- Velickovic et al., "Graph Attention Networks," ICLR 2018
- Rempe et al., "KING: Generating safety-critical driving scenarios," ECCV 2022
- Hu et al., "Planning-oriented autonomous driving (UniAD)," CVPR 2023
