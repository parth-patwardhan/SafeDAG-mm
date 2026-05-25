#!/bin/bash
#SBATCH --job-name=col_avoid
#SBATCH --output=/no_backups/d1551/d1551/logs/collision_avoidance_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/collision_avoidance_%j.err
#SBATCH --time=08:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=st188889@stud.uni-stuttgart.de

echo "============================================================"
echo "Collision Avoidance Training + Video Generation"
echo "Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "Time: $(date)"
echo "============================================================"

P=/no_backups/d1551/d1551
cd $P && source $P/env/bin/activate

# Step 1: Generate collision video
echo ""
echo "=== Generating collision video ==="
python -u src/visualization/generate_collision_video.py

# Step 2: Train collision avoidance models (Pareto sweep)
echo ""
echo "=== Training collision avoidance models ==="
python -u src/training/train_collision_avoidance.py \
    --epochs 60 \
    --batch_size 128 \
    --num_workers 8 \
    --device auto

echo ""
echo "============================================================"
echo "Done: $(date)"
echo "============================================================"
