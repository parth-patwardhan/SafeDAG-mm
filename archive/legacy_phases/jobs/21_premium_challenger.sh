#!/bin/bash
#SBATCH --job-name=prem_ch
#SBATCH --output=/no_backups/d1551/d1551/logs/premium_ch_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/premium_ch_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

echo "============================================================"
echo "Premium Showcase Videos — Challenger Dataset"
echo "Time: $(date)"
echo "============================================================"

P=/no_backups/d1551/d1551
cd $P && source $P/env/bin/activate

pip install shapely --quiet 2>/dev/null

python -u src/visualization/premium_videos.py \
    --data_root /data/public/Challenger/data/advnusc \
    --version v1.0-trainval \
    --checkpoint $P/checkpoints/final_challenger_comparison/safedag.pt \
    --dataset_name final_challenger \
    --n_candidates 100 \
    --n_best 5

echo "Done: $(date)"
