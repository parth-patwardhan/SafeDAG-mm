#!/bin/bash
#SBATCH --job-name=orig_vs_adv
#SBATCH --output=/no_backups/d1551/d1551/logs/orig_vs_adv_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/orig_vs_adv_%j.err
#SBATCH --time=03:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

echo "============================================================"
echo "Deliverable 1: Original vs Adversarial side-by-side videos"
echo "Time: $(date)"
echo "============================================================"

P=/no_backups/d1551/d1551
cd $P && source $P/env/bin/activate

python -u src/visualization/original_vs_adversarial.py \
    --data_root /data/public/Nuscenes/v1.0-trainval \
    --version v1.0-trainval \
    --n_candidates 80 \
    --n_videos 15

echo "Done: $(date)"
