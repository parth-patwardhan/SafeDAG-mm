# Collision-Aware Trajectory Prediction for Modified Driving Scenarios

**Master's Thesis** — University of Stuttgart, Institute for Parallel and Distributed Systems (IPVS)  
**Student:** Parth Patwardhan (st188889)  
**Supervisor:** Prof. Dr. Bin Yang  
**Advisor:** Khaled Sayem  
**Period:** December 2024 – May 2025  

---

## Overview

Autonomous driving simulation pipelines need to test thousands of scenarios before deployment. A common task is **dynamic scenario modification** — inserting a new vehicle into an existing recorded scene to test edge-case robustness. The problem: current pipelines respond by regenerating the entire environment from scratch, which takes **30–45 minutes per scenario**.

This thesis addresses the root cause: the lack of a **collision-aware trajectory predictor** that can reason about newly inserted agents and generate safe trajectories for existing agents on-the-fly, without triggering a full regeneration.

---

## Results Summary

| Model | Val ADE ↓ | Val FDE ↓ | Collision Rate ↓ |
|---|---|---|---|
| Baseline LSTM | 0.1852 m | 0.3482 m | 0.04% |
| **Collision-Aware (ours)** | 0.2049 m | 0.3644 m | **0.02%** |
| *Change* | *+10.6%* | *+4.7%* | ***−60.0%*** |

The collision-aware model achieves a **60% reduction in predicted collision rate** at the cost of only **2 cm** in average trajectory error — a favourable safety-accuracy trade-off for simulation applications.

---

## Project Status

| Phase | Description | Status |
|---|---|---|
| **Phase 1** | nuScenes data pipeline — 3,644 train / 1,943 val trajectory windows | ✅ Complete |
| **Phase 2** | Baseline seq2seq LSTM — ADE 0.1852 m | ✅ Complete |
| **Phase 3** | Collision-aware social LSTM — 60% collision reduction | ✅ Complete |
| **Phase 4** | Graph Attention Network + full nuScenes on GPU | 🔄 In Progress |
| **Phase 5** | UniAD planning integration + closed-loop evaluation | 📅 Planned |
| **Phase 6** | Full thesis writing + submission | 📅 Planned |

---

## Repository Structure

```
d1551/
├── data/
│   └── raw/v1.0-mini/          # nuScenes v1.0-mini dataset (not tracked in git)
├── experiments/
│   ├── baseline_lstm/           # Training history + checkpoints
│   └── collision_aware/         # Training history + checkpoints
├── notebooks/
│   ├── 01_test_everything.ipynb # Environment + dependency checks
│   ├── 02_load_nuscenes.ipynb   # Data pipeline + trajectory visualisation
│   ├── 03_train_baseline.ipynb  # Baseline LSTM training + evaluation
│   └── 04_train_collision_aware.ipynb  # Collision-aware model + comparison
├── src/
│   ├── data/
│   │   └── nuscenes_dataset.py  # Trajectory extraction from nuScenes
│   ├── models/
│   │   ├── lstm_predictor.py    # Baseline seq2seq LSTM
│   │   └── collision_aware_predictor.py  # Social LSTM with collision penalty
│   └── training/
│       ├── trainer.py           # Training loop, ADE/FDE metrics, checkpointing
│       └── collision_loss.py    # Hinge collision penalty + combined loss
├── thesis/
│   └── figures/                 # All generated plots for the thesis document
├── requirements.txt
└── README.md
```

---

## Architecture

### Baseline LSTM
Standard sequence-to-sequence predictor. Encodes observed history via an LSTM, decodes future positions autoregressively. **407,746 parameters.**

```
history (4 steps, x/y) → Encoder LSTM → Decoder LSTM → prediction (6 steps, x/y)
```

### Collision-Aware Social LSTM
Extends the baseline with social context encoding and a collision penalty loss term. **706,242 parameters.**

```
Target history    → Target Encoder LSTM  ──┐
                                            ├→ Fusion MLP → Decoder LSTM → prediction
Neighbour histories → Shared Neighbour    ──┘
                      Encoder + Max-Pool
                      (social context)
```

The training loss combines MSE with a hinge collision penalty:

```
L_total = L_MSE + λ · L_collision       (λ = 0.1, safety margin δ = 3.0 m)
```

---

## Setup

### Requirements
- Python 3.11
- macOS (Intel) or Linux
- nuScenes v1.0-mini dataset

### Installation

```bash
git clone https://github.tik.uni-stuttgart.de/iss-theses/d1551.git
cd d1551
python3.11 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

### Dataset
Download nuScenes v1.0-mini from [nuscenes.org](https://www.nuscenes.org/nuscenes) and place it at:
```
data/raw/v1.0-mini/
```

### Run

```bash
# Step 1 — verify everything works
jupyter notebook notebooks/01_test_everything.ipynb

# Step 2 — load data and visualise trajectories
jupyter notebook notebooks/02_load_nuscenes.ipynb

# Step 3 — train baseline LSTM
jupyter notebook notebooks/03_train_baseline.ipynb

# Step 4 — train collision-aware model and compare
jupyter notebook notebooks/04_train_collision_aware.ipynb
```

> **Mac note:** All notebooks use `matplotlib.use('Agg')` and `num_workers=0` for full macOS compatibility. No changes needed.

---

## Key Findings

**1. Social context drives safety, not the penalty directly.**  
The collision penalty term stays approximately constant (~0.022) throughout training rather than decreasing. This indicates the model learns collision avoidance through the neighbour encoder's spatial representations, with the penalty acting as a regulariser rather than the primary learning signal.

**2. Favourable safety-accuracy trade-off.**  
The 60% collision rate reduction costs only 2 cm in ADE — well within acceptable bounds for simulation, where physically plausible safe trajectories matter more than exact trajectory reproduction.

**3. Max-pooling outperforms mean-pooling for safety.**  
Max-pooling over neighbour encodings captures the most salient nearby agent, which is the one that most influences whether a collision occurs.

---

## Dataset Statistics

| Property | Value |
|---|---|
| Dataset | nuScenes v1.0-mini |
| Scenes | 10 (Boston + Singapore) |
| Annotation rate | 2 Hz |
| Observed history | 4 timesteps (2 seconds) |
| Prediction horizon | 6 timesteps (3 seconds) |
| Training samples | 3,644 |
| Validation samples | 1,943 |
| Max neighbours | 10 per sample |
| Vehicle categories | car, truck, bus, motorcycle, bicycle |

---

## Planned Extensions

- **Graph Attention Network** — replace LSTM max-pooling with a GAT interaction model where agents are nodes and edges encode proximity and relative velocity
- **Full nuScenes training** — scale to 700 scenes on the university GPU pool
- **UniAD integration** — use the collision-aware predictor as the trajectory backend for the UniAD planning module, enabling closed-loop evaluation of dynamically modified scenarios
- **Multi-modal prediction** — top-K trajectory outputs with probabilities via a mixture density network head

---

## References

- Caesar et al., "nuScenes: A multimodal dataset for autonomous driving," CVPR 2020
- Alahi et al., "Social LSTM: Human trajectory prediction in crowded spaces," CVPR 2016
- Gupta et al., "Social GAN: Socially acceptable trajectories with GANs," CVPR 2018
- Li et al., "GRIP++: Enhanced graph interaction prediction," arXiv 2019
- Salzmann et al., "Trajectron++," ECCV 2020
- Hu et al., "Planning-oriented autonomous driving (UniAD)," CVPR 2023
- Gao et al., "MagicDrive V2," arXiv 2024
