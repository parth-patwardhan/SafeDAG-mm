#!/bin/bash
#SBATCH --job-name=train_nuscenes
#SBATCH --output=/no_backups/d1551/d1551/logs/train_nuscenes_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/train_nuscenes_%j.err
#SBATCH --time=24:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=d1551@stud.uni-stuttgart.de

NUSCENES_ROOT=/data/public/Nuscenes/v1.0-trainval
PROJECT=/no_backups/d1551/d1551
mkdir -p $PROJECT/logs $PROJECT/checkpoints/nuscenes

echo "================================================"
echo "Training DA-CA-LSTM on nuScenes full (1000 scenes)"
echo "Node: $(hostname)"
echo "GPU:  $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "Time: $(date)"
echo "================================================"

cd $PROJECT
source $PROJECT/env/bin/activate

python -c "
import torch
print('CUDA:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    print('VRAM:', round(torch.cuda.get_device_properties(0).total_memory/1e9,1), 'GB')
"

python src/training/train_dynamic_aware_model.py \
    --dataset nuscenes \
    --data_root $NUSCENES_ROOT \
    --nuscenes_version v1.0-trainval \
    --cache_dir $PROJECT/data/adversarial_cache/nuscenes \
    --output_dir $PROJECT/checkpoints/nuscenes \
    --obs_len 8 \
    --pred_len 12 \
    --max_neighbors 6 \
    --hidden_dim 128 \
    --prov_embed_dim 8 \
    --batch_size 128 \
    --epochs 100 \
    --lr 1e-3 \
    --lambda_collision 0.5 \
    --adv_weight 2.0 \
    --patience 15 \
    --num_workers 0 \
    --device cuda \
    --save_every 10

echo "================================================"
echo "nuScenes training done: $(date)"
echo "Best model: $PROJECT/checkpoints/nuscenes/best_model.pt"
echo "Next: sbatch jobs/03_train_challenger.sh"
echo "================================================"
