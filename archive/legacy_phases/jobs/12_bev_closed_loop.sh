#!/bin/bash
#SBATCH --job-name=bev_demo
#SBATCH --output=/no_backups/d1551/d1551/logs/bev_demo_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/bev_demo_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

echo "============================================================"
echo "Closed-Loop BEV Demo: Original → Crash → Avoidance"
echo "Time: $(date)"
echo "============================================================"

P=/no_backups/d1551/d1551
cd $P && source $P/env/bin/activate

# Install shapely for polygon operations
pip install shapely --quiet 2>/dev/null

python -u src/visualization/bev_closed_loop_demo.py \
    --data_root /data/public/Challenger/data/advnusc \
    --version v1.0-trainval \
    --n_scenes 4

echo "Done: $(date)"
