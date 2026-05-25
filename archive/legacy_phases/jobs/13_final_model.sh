#!/bin/bash
#SBATCH --job-name=final
#SBATCH --output=/no_backups/d1551/d1551/logs/final_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/final_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=st188889@stud.uni-stuttgart.de

echo "============================================================"
echo "FINAL MODEL: SafeDAG-LSTM Training Pipeline"
echo "Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "Time: $(date)"
echo "============================================================"

P=/no_backups/d1551/d1551
cd $P && source $P/env/bin/activate

pip install shapely --quiet 2>/dev/null

# Clear old caches to force re-extraction with improved settings
rm -rf $P/data/adversarial_cache/final/

python -u src/training/train_final.py \
    --data_root /data/public/Challenger/data/advnusc \
    --version v1.0-trainval \
    --epochs 80 \
    --batch_size 64 \
    --hidden_dim 128 \
    --num_workers 8 \
    --device auto \
    --dataset_name final

echo "Done: $(date)"
