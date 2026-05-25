#!/bin/bash
#SBATCH --job-name=premium_viz
#SBATCH --output=/no_backups/d1551/d1551/logs/premium_viz_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/premium_viz_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

echo "============================================================"
echo "Premium Showcase Videos for Khaled"
echo "Time: $(date)"
echo "============================================================"

P=/no_backups/d1551/d1551
cd $P && source $P/env/bin/activate

pip install shapely --quiet 2>/dev/null

python -u src/visualization/premium_videos.py \
    --data_root /data/public/Nuscenes/v1.0-trainval \
    --version v1.0-trainval \
    --checkpoint $P/checkpoints/final_nuscenes_comparison/safedag.pt \
    --dataset_name final_nuscenes \
    --n_candidates 120 \
    --n_best 5

echo "Done: $(date)"
