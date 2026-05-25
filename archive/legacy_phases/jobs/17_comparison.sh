#!/bin/bash
#SBATCH --job-name=compare
#SBATCH --output=/no_backups/d1551/d1551/logs/comparison_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/comparison_%j.err
#SBATCH --time=24:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=st188889@stud.uni-stuttgart.de

echo "============================================================"
echo "5-Model Comparison: All models on both datasets"
echo "Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "Time: $(date)"
echo "============================================================"

P=/no_backups/d1551/d1551
cd $P && source $P/env/bin/activate

# Challenger (smaller, faster)
echo ""
echo "========== CHALLENGER =========="
python -u src/training/train_comparison.py \
    --dataset_name final_challenger \
    --epochs 100 \
    --batch_size 64 \
    --hidden_dim 128 \
    --num_workers 8 \
    --device auto

# nuScenes (larger)
echo ""
echo "========== NUSCENES =========="
python -u src/training/train_comparison.py \
    --dataset_name final_nuscenes \
    --epochs 100 \
    --batch_size 64 \
    --hidden_dim 128 \
    --num_workers 8 \
    --device auto

echo "All done: $(date)"
