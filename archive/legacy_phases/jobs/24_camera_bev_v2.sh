#!/bin/bash
#SBATCH --job-name=cam_v2
#SBATCH --output=/no_backups/d1551/d1551/logs/cam_v2_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/cam_v2_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

echo "Camera+BEV v2 (fixed road segments + all vehicles)"
echo "Time: $(date)"

P=/no_backups/d1551/d1551
cd $P && source $P/env/bin/activate

pip install shapely pillow --quiet 2>/dev/null

python -u src/visualization/camera_bev_v2.py \
    --data_root /data/public/Nuscenes/v1.0-trainval \
    --version v1.0-trainval \
    --checkpoint $P/checkpoints/final_nuscenes_comparison/safedag.pt \
    --n_candidates 60 \
    --n_videos 15 \
    --camera CAM_FRONT \
    --device auto

echo "Done: $(date)"
