#!/bin/bash
#SBATCH --job-name=test_da_lstm
#SBATCH --output=/no_backups/d1551/d1551/logs/test_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/test_%j.err
#SBATCH --time=00:30:00
#SBATCH --partition=stud
#SBATCH --qos=interactive
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=d1551@stud.uni-stuttgart.de

# Sanity test: trains DA-CA-LSTM on synthetic data for 5 epochs
# Proves model runs on GPU before touching real data
# Submit: sbatch jobs/01_test_model.sh

PROJECT=/no_backups/d1551/d1551
mkdir -p $PROJECT/logs $PROJECT/checkpoints/test_synthetic

echo "================================================"
echo "DA-CA-LSTM Sanity Test (synthetic data)"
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
"

python src/training/train_dynamic_aware_model.py \
    --dataset synthetic \
    --epochs 5 \
    --batch_size 32 \
    --hidden_dim 64 \
    --device cuda \
    --output_dir $PROJECT/checkpoints/test_synthetic

echo "================================================"
echo "Test done: $(date)"
echo "If Training complete appears above - model works on GPU"
echo "Next: sbatch jobs/02_train_nuscenes.sh"
echo "================================================"
