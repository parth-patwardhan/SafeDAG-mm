#!/bin/bash
#SBATCH --job-name=bev_viz
#SBATCH --output=/no_backups/d1551/d1551/logs/bev_viz_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/bev_viz_%j.err
#SBATCH --time=00:30:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

echo "============================================================"
echo "BEV Map Visualization"
echo "Time: $(date)"
echo "============================================================"

P=/no_backups/d1551/d1551
cd $P && source $P/env/bin/activate

python -u src/visualization/visualize_bev_maps.py

echo "Done: $(date)"
