#!/bin/bash
#SBATCH --job-name=mm_train
#SBATCH --partition=stud
#SBATCH --qos=batch
# Prefer the fastest GPU available; fall back to whatever the scheduler gives us.
# (NVIDIA Tesla V100 / RTX 3090 / A100 if present on stud partition; remove
#  the --constraint line if the cluster rejects it.)
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --output=/no_backups/d1551/d1551/logs/41_train_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/41_train_%j.err

# ─────────────────────────────────────────────────────────────────────
# Phase 2: train SafeDAG-MM from scratch on nuScenes, then Challenger.
# Caches must already exist (run 40_regen.sh first).
# Uses early stopping (patience=15), max 150 epochs.
# ─────────────────────────────────────────────────────────────────────

set -euo pipefail

P=/no_backups/d1551/d1551
cd "$P"

echo "============================================================"
echo "  Phase 2/3 — Train SafeDAG-MM from scratch"
echo "  Started: $(date)"
echo "  Host:    $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo "============================================================"

source "$P/env/bin/activate" 2>/dev/null || \
    source /no_backups/d1551/.pyenv/versions/3.12.12/envs/venv/bin/activate
module load cuda 2>/dev/null || true

python -c "import shapely" 2>/dev/null || pip install shapely --quiet

mkdir -p "$P/logs" "$P/checkpoints" "$P/results"

# ── 1. Train on nuScenes (the larger dataset, do first) ────────────
echo ""
echo "── Training SafeDAG-MM on nuScenes (150 epochs max, ES=15) ───"
python -u "$P/src/training/train_safedag_mm.py" \
    --data_root    /data/public/Nuscenes/v1.0-trainval \
    --version      v1.0-trainval \
    --dataset_name final_mm_nuscenes \
    --epochs       150 \
    --patience     15 \
    --batch_size   128 \
    --hidden_dim   128 \
    --num_modes    6 \
    --num_workers  0 \
    --seed         42 \
    --device       auto

# ── 2. Train on Challenger ─────────────────────────────────────────
echo ""
echo "── Training SafeDAG-MM on Challenger (150 epochs max, ES=15) ─"
python -u "$P/src/training/train_safedag_mm.py" \
    --data_root    /data/public/Challenger/data/advnusc \
    --version      v1.0-trainval \
    --dataset_name final_mm_challenger \
    --epochs       150 \
    --patience     15 \
    --batch_size   128 \
    --hidden_dim   128 \
    --num_modes    6 \
    --num_workers  0 \
    --seed         42 \
    --device       auto

echo ""
echo "============================================================"
echo "  Training done: $(date)"
echo "  Checkpoints:"
ls -la "$P/checkpoints/final_mm_nuscenes/"   2>/dev/null || true
ls -la "$P/checkpoints/final_mm_challenger/" 2>/dev/null || true
echo ""
echo "  Next: sbatch jobs/42_eval_mm.sh"
echo "============================================================"
