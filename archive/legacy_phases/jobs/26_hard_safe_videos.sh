#!/bin/bash
#SBATCH --job-name=hard_vid
#SBATCH --output=/no_backups/d1551/d1551/logs/hard_vid_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/hard_vid_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

echo "============================================================"
echo "Hard-Safe Videos: Camera + BEV + Zero-Collision Trajectories"
echo "Time: $(date)"
echo "============================================================"

P=/no_backups/d1551/d1551
cd $P && source $P/env/bin/activate

pip install shapely pillow --quiet 2>/dev/null

python -u src/visualization/videos_hard_safe.py \
    --data_root /data/public/Nuscenes/v1.0-trainval \
    --version v1.0-trainval \
    --checkpoint $P/checkpoints/final_nuscenes_comparison/safedag.pt \
    --n_scan 80 \
    --n_videos 15 \
    --safety_radius 2.5 \
    --device auto

echo "Done: $(date)"
