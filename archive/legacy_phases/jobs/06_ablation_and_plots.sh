#!/bin/bash
#SBATCH --job-name=ablation
#SBATCH --output=/no_backups/d1551/d1551/logs/ablation_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/ablation_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=st188889@stud.uni-stuttgart.de

echo "============================================================"
echo "Job: Ablation Study + Visualization + Plots"
echo "Node: $(hostname)"
echo "GPU:  $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "Time: $(date)"
echo "============================================================"

PROJECT_DIR=/no_backups/d1551/d1551
cd $PROJECT_DIR
source $PROJECT_DIR/env/bin/activate

python -u src/experiments/run_ablation_and_plots.py \
    --base_cache $PROJECT_DIR/data/adversarial_cache/nuscenes/nuscenes_train_base.pkl \
    --adv_val_cache $PROJECT_DIR/data/adversarial_cache/nuscenes/v2_adv_val.pkl \
    --eval_results $PROJECT_DIR/results/evaluation_results.json \
    --fig_dir $PROJECT_DIR/outputs/thesis_figures \
    --ablation_epochs 50 \
    --batch_size 128 \
    --num_workers 8 \
    --device auto

echo ""
echo "============================================================"
echo "Ablation done: $(date)"
echo "Figures: $PROJECT_DIR/outputs/thesis_figures/"
echo "============================================================"
