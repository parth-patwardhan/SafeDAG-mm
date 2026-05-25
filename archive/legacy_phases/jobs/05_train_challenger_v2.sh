#!/bin/bash
#SBATCH --job-name=challenger2
#SBATCH --output=/no_backups/d1551/d1551/logs/train_challenger_v2_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/train_challenger_v2_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=st188889@stud.uni-stuttgart.de

echo "============================================================"
echo "Job: DA-CA-LSTM v2 (Mixed Clean + Adversarial Training)"
echo "Node: $(hostname)"
echo "GPU:  $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "Time: $(date)"
echo "============================================================"

PROJECT_DIR=/no_backups/d1551/d1551
cd $PROJECT_DIR
source $PROJECT_DIR/env/bin/activate

python -u src/training/train_challenger_v2.py \
    --base_cache $PROJECT_DIR/data/adversarial_cache/nuscenes/nuscenes_train_base.pkl \
    --adv_cache_dir $PROJECT_DIR/data/adversarial_cache/nuscenes \
    --checkpoint_dir $PROJECT_DIR/checkpoints/nuscenes \
    --obs_len 8 \
    --pred_len 12 \
    --max_neighbors 6 \
    --hidden_dim 128 \
    --provenance_dim 32 \
    --batch_size 128 \
    --epochs 100 \
    --lr 1e-3 \
    --lambda_collision 0.3 \
    --num_workers 8 \
    --device auto \
    --print_every 5

echo ""
echo "============================================================"
echo "DA-CA-LSTM v2 done: $(date)"
echo "============================================================"
