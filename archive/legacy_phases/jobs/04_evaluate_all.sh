#!/bin/bash
#SBATCH --job-name=eval_all
#SBATCH --output=/no_backups/d1551/d1551/logs/eval_all_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/eval_all_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=st188889@stud.uni-stuttgart.de

echo "============================================================"
echo "Job: Full Model Evaluation"
echo "Node: $(hostname)"
echo "GPU:  $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "Time: $(date)"
echo "============================================================"

PROJECT_DIR=/no_backups/d1551/d1551
cd $PROJECT_DIR
source $PROJECT_DIR/env/bin/activate

python -u src/evaluation/evaluate_all_models.py \
    --base_cache $PROJECT_DIR/data/adversarial_cache/nuscenes/nuscenes_train_base.pkl \
    --adv_val_cache $PROJECT_DIR/data/adversarial_cache/nuscenes/nuscenes_train_adversarial_val.pkl \
    --challenger_checkpoint $PROJECT_DIR/checkpoints/nuscenes/best_challenger.pt \
    --output_dir $PROJECT_DIR/results \
    --obs_len 8 \
    --pred_len 12 \
    --max_neighbors 6 \
    --hidden_dim 128 \
    --batch_size 128 \
    --baseline_epochs 50 \
    --num_workers 8 \
    --device auto

echo ""
echo "============================================================"
echo "Evaluation done: $(date)"
echo "Results: $PROJECT_DIR/results/evaluation_results.json"
echo "============================================================"
