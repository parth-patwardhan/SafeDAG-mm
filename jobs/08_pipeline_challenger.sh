#!/bin/bash
#SBATCH --job-name=pipe_chal
#SBATCH --output=/no_backups/d1551/d1551/logs/pipeline_challenger_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/pipeline_challenger_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=st188889@stud.uni-stuttgart.de

echo "============================================================"
echo "Pipeline: Challenger advnusc (full: extract → train → eval)"
echo "Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "Time: $(date)"
echo "============================================================"

P=/no_backups/d1551/d1551
cd $P && source $P/env/bin/activate

python -u src/training/cross_dataset_pipeline.py \
    --dataset_name challenger_advnusc \
    --data_root /data/public/Challenger/data/advnusc \
    --version v1.0-trainval \
    --obs_len 8 --pred_len 12 --max_neighbors 6 \
    --hidden_dim 128 --batch_size 128 --train_epochs 60 \
    --num_workers 8 --device auto

echo "Done: $(date)"
