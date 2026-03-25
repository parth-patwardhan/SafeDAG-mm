# Collision-Aware Trajectory Prediction for Modified Driving Scenarios

**Student:** Parth Patwardhan (st188889 / d1551)  
**Supervisor:** Prof. Dr. Bin Yang | **Advisor:** Khaled Sayem  
**Institute:** IPVS / ISS, University of Stuttgart  
**Duration:** December 2024 – April 2026  

---

## What This Thesis Is About

Autonomous vehicles must predict where surrounding cars will go next — this is called *trajectory prediction*. The problem is that state-of-the-art models like Trajectron++ and QCNet are trained and tested only on normal, uneventful traffic data. The moment an unexpected vehicle cuts in or forces a near-collision, these models have no way to recognise the threat or respond safely. Our experiments confirm this: under adversarial attack, existing models reach collision rates of **61–70%**.

This thesis builds a system that does two things:
1. **Inserts realistic adversarial vehicles** into existing recorded driving scenes — vehicles that follow real lane geometry, make turns, change lanes, and cut in — to stress-test prediction models.
2. **Trains a new model, SafeDAG-LSTM**, that is explicitly aware of which agents are suspicious and predicts safe trajectories even under attack.

---

## Three Core Contributions

### 1. Lane-Following Adversarial Agent (BEV-Level Scenario Editor)
Located in `src/adversarial/lane_adversarial.py`

A gradient-free scenario editor that inserts an adversarial vehicle into any nuScenes scene. Rather than a simple constant-velocity agent, this system:
- Queries the nuScenes map API for real lane centerlines
- Generates three candidate behaviours: lane-following, lane-change (cosine-blended), and template perturbation
- Selects the most dangerous candidate based on minimum distance to the ego vehicle's future path
- Produces realistic cut-in and near-collision scenarios

This is inspired by the CAT framework (CoRL 2023) but operates directly on real Bird's Eye View (BEV) map data — no scene re-rendering needed.

### 2. SafeDAG-LSTM — The Prediction Model
Located in `src/models/safe_dag_lstm.py`

A novel trajectory predictor with four architectural elements working together:

| Component | What it does |
|---|---|
| **Provenance embedding** | 32-dim learned vector that marks whether an agent is original or adversarially inserted. Gated by a sigmoid so the model learns to pay extra attention to unfamiliar agents. |
| **Multi-head GAT** | Graph Attention Network for modelling social interactions between all agents. Replaces the max-pooling used in simpler Social LSTM variants. |
| **Road boundary encoder** | Encodes nearby lane polylines via an MLP with attention. Gives the model awareness of where it is physically allowed to go. |
| **Safety projection layer** | Differentiable post-processing at inference time that nudges predictions away from collision zones without retraining. |

**Training:** Multi-objective loss combining MSE (accuracy) + collision avoidance + road compliance + trajectory smoothness. Lambda weights kept intentionally small (λ_col=0.15, λ_road=0.05, λ_smooth=0.05) to avoid sacrificing ADE for safety during training.

### 3. Cross-Dataset Evaluation Pipeline
Located in `src/training/train_comparison.py` and `src/evaluation/`

A five-model comparison run on both nuScenes (full, 850 scenes) and Challenger adversarial nuScenes (156 scenes). All models trained from the same data splits under identical conditions for a fair comparison.

---

## Results

### nuScenes Full Dataset (9,254 samples, 100 epochs)

| Model | Params | ADE (m) | Collision (clean) | Collision (adversarial) | Δ |
|---|---|---|---|---|---|
| Baseline LSTM | 407K | 3.70 | 21.3% | 70.1% | +48.8pp |
| CA-LSTM | 706K | 4.01 | 21.9% | 68.2% | +46.4pp |
| Trajectron++ (simplified) | 504K | 4.90 | 21.8% | 61.0% | +39.3pp |
| QCNet (simplified) | 1,007K | 5.65 | 21.6% | 65.0% | +43.4pp |
| **SafeDAG-LSTM (ours)** | **822K** | **4.13** | **0.7%** | **5.0%** | **+4.3pp** |

### Challenger Cross-Dataset Validation

SafeDAG-LSTM: **6.6% adversarial collision rate** (+5.3pp degradation) vs 60–75% for all baselines.

### Key Takeaway

> SafeDAG-LSTM achieves **93% fewer collisions under adversarial attack** with only a 0.43m ADE increase. The model degrades by just +4.3 percentage points under attack; baselines degrade by +39–49pp. Results are consistent across both datasets.

---

## Repository Structure

```
d1551/
├── src/
│   ├── adversarial/
│   │   └── lane_adversarial.py       # BEV adversarial agent insertion
│   ├── models/
│   │   └── safe_dag_lstm.py          # SafeDAG-LSTM architecture
│   ├── data/
│   │   ├── nuscenes_dataset.py       # nuScenes data loader
│   │   └── modified_dataset.py       # Dataset with adversarial agents
│   ├── training/
│   │   ├── train_comparison.py       # 5-model comparison pipeline (main)
│   │   └── train_challenger_v2.py    # Mixed clean+adversarial training
│   └── evaluation/
│       ├── evaluate_all_models.py    # Full evaluation with all metrics
│       ├── cross_dataset_pipeline.py # Cross-dataset (Challenger) eval
│       └── run_ablation_and_plots.py # Ablation study + figure generation
├── jobs/
│   ├── 03_train_nuscenes.sh          # nuScenes full training job
│   ├── 04_train_challenger.sh        # Challenger training job
│   ├── 05_eval_all.sh                # Evaluation job
│   ├── 06_cross_dataset.sh           # Cross-dataset evaluation job
│   ├── 07_ablation.sh                # Ablation study job
│   ├── 08_visualize.sh               # BEV visualisation job
│   └── 09_comparison.sh              # Final comparison job
├── checkpoints/
│   ├── nuscenes/
│   │   └── best_challenger_v2.pt     # Best model checkpoint
│   └── challenger/
├── data/
│   └── adversarial_cache/            # Cached adversarial scenarios
├── results/                          # JSON/CSV evaluation outputs
├── outputs/
│   └── thesis_figures/               # All thesis figures + MP4 videos
│       ├── bev_visualizations/       # Per-scene BEV PNG frames
│       ├── comparison_plots/         # ADE/collision bar charts
│       └── animations/               # Crash vs avoidance MP4 videos
└── env/                              # Python virtual environment
```

---

## Environment Setup

### Cluster (Primary — University of Stuttgart GPU Cluster)

```bash
# SSH in via VS Code Remote SSH
# Host: login1 (via access.iss.uni-stuttgart.de)

# Activate environment
source /no_backups/d1551/d1551/env/bin/activate

# Navigate to project
cd /no_backups/d1551/d1551
```

**Datasets on cluster:**
- nuScenes v1.0-trainval: `/data/public/Nuscenes/v1.0-trainval`
- Challenger adversarial nuScenes: `/data/public/Challenger/data/advnusc`

**Slurm parameters:**
```bash
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
```

### Local Mac (Prototyping Only)

```bash
# Clone and set up
git clone git@github.tik.uni-stuttgart.de:iss-theses/d1551.git
cd d1551
python3 -m venv env && source env/bin/activate
pip install -r requirements.txt
```

**Known local quirks:**
- Use `num_workers=0` in all DataLoaders (macOS multiprocessing + CUDA issues)
- Remove `verbose=True` from `ReduceLROnPlateau` (incompatible with PyTorch 2.7+)
- nuScenes dataroot must point to `v1.0-trainval/` directly, not the parent

---

## Running the Pipeline

### Full Training + Evaluation (on cluster)
```bash
# Submit jobs in order
sbatch jobs/03_train_nuscenes.sh       # ~20–24h on GTX 1080 Ti
sbatch jobs/04_train_challenger.sh
sbatch jobs/05_eval_all.sh
sbatch jobs/06_cross_dataset.sh
sbatch jobs/07_ablation.sh
sbatch jobs/08_visualize.sh
```

### Quick Local Test
```bash
# Sanity-check the model forward pass
python src/models/safe_dag_lstm.py

# Run test setup
python test_setup.py
```

---

## Known Issues & Environment Notes

| Issue | Fix |
|---|---|
| `ReduceLROnPlateau verbose` TypeError | Remove `verbose=True` argument |
| CUDA forking error with DataLoader | Set `num_workers=0` |
| nuScenes "version not found" error | Set dataroot to `v1.0-trainval/`, not parent |
| Shell heredoc file corruption | Write files via inline Python scripts only |

---

## Thesis Status (March 2026)

**Completed:**
- ✅ Lane-following adversarial agent (3 strategies)
- ✅ SafeDAG-LSTM model (822K params)
- ✅ 5-model comparison pipeline
- ✅ Full training on nuScenes (850 scenes) and Challenger (156 scenes) at 100 epochs
- ✅ BEV visualisations (PNG + MP4 animations, crash vs avoidance)
- ✅ All code committed to GitLab

**Remaining:**
- 📝 Thesis write-up (LaTeX, ~60 pages, ISS template)
- 🖼 Cherry-pick best visualisation scenes for thesis figures
- 📊 (Optional) ablation study isolating each component's contribution
- 🎯 Final presentation slides
- 📅 Submission deadline: end of April 2026

---

## Citation / Reference

If you build on this work, please cite:

```
Parth Patwardhan. "Collision-Aware Trajectory Prediction for Modified Driving Scenarios."
Master's Thesis, University of Stuttgart, IPVS/ISS, April 2026.
Supervisor: Prof. Dr. Bin Yang. Advisor: Khaled Sayem.
```
