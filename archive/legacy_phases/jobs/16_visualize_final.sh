#!/bin/bash
#SBATCH --job-name=viz_final
#SBATCH --output=/no_backups/d1551/d1551/logs/viz_final_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/viz_final_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

echo "============================================================"
echo "Final Visualization: BEV + SafeDAG-LSTM Predictions"
echo "Time: $(date)"
echo "============================================================"

P=/no_backups/d1551/d1551
cd $P && source $P/env/bin/activate

pip install shapely --quiet 2>/dev/null

# Visualize on Challenger data with Challenger-trained model
python -u src/visualization/visualize_final.py \
    --data_root /data/public/Challenger/data/advnusc \
    --version v1.0-trainval \
    --checkpoint $P/checkpoints/final_challenger/safedag.pt \
    --dataset_name final_challenger \
    --n_scenes 6

echo "Done: $(date)"
