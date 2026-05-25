#!/bin/bash
#SBATCH --job-name=hard_safety
#SBATCH --output=/no_backups/d1551/d1551/logs/hard_safety_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/hard_safety_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

echo "============================================================"
echo "Hard Safety Projection Evaluation"
echo "Time: $(date)"
echo "============================================================"

P=/no_backups/d1551/d1551
cd $P && source $P/env/bin/activate

pip install shapely --quiet 2>/dev/null

echo ""
echo "========== NUSCENES =========="
python -u src/evaluation/eval_hard_safety.py \
    --dataset_name final_nuscenes \
    --checkpoint $P/checkpoints/final_nuscenes_comparison/safedag.pt \
    --safety_radius 2.5

echo ""
echo "========== CHALLENGER =========="
python -u src/evaluation/eval_hard_safety.py \
    --dataset_name final_challenger \
    --checkpoint $P/checkpoints/final_challenger_comparison/safedag.pt \
    --safety_radius 2.5

echo "All done: $(date)"
