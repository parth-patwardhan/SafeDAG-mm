#!/bin/bash
#SBATCH --job-name=cmp_videos
#SBATCH --output=/no_backups/d1551/d1551/logs/comparison_videos_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/comparison_videos_%j.err
#SBATCH --time=06:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --exclude=linse2,linse3,linse9,linse10
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=st188889@stud.uni-stuttgart.de

set -e

echo "============================================================"
echo "  All-5-Model Comparison Videos"
echo "  Node: $(hostname)"
echo "  GPU:  $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)"
echo "  Time: $(date)"
echo "============================================================"

P=/no_backups/d1551/d1551
cd "$P" && source "$P/env/bin/activate"

pip install shapely --quiet 2>/dev/null

# ── nuScenes comparison (full dataset, 120 candidates, top 3 videos) ─────────
echo ""
echo "=== nuScenes: 5-model comparison videos ==="
python -u src/visualization/comparison_videos.py \
    --data_root /data/public/Nuscenes/v1.0-trainval \
    --version v1.0-trainval \
    --dataset_name final_nuscenes \
    --n_candidates 400 \
    --n_best 6 \
    --hidden_dim 128 \
    --device auto

echo ""
echo "============================================================"
echo "  Done: $(date)"
echo "  Outputs: outputs/thesis_figures/safedag_knockout/"
echo "  Files:"
ls -lh "$P/outputs/thesis_figures/safedag_knockout/" 2>/dev/null || true
echo "============================================================"
