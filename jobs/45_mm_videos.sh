#!/bin/bash
#SBATCH --job-name=mm_videos
#SBATCH --output=/no_backups/d1551/d1551/logs/mm_videos_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/mm_videos_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

set -euo pipefail

P=/no_backups/d1551/d1551
cd "$P"

echo "============================================================"
echo "  SafeDAG-MM video pipeline (K=6 -> projection -> smoother -> filter)"
echo "  Started: $(date)"
echo "  Host:    $(hostname)"
echo "============================================================"

source "$P/env/bin/activate" 2>/dev/null || \
    source /no_backups/d1551/.pyenv/versions/3.12.12/envs/venv/bin/activate
module load cuda 2>/dev/null || true

python -c "import shapely, PIL" 2>/dev/null || pip install shapely pillow --quiet

# Detect actual visualisation dir name
if [ -f "$P/src/visualisation/videos_final_mm.py" ]; then
    SCRIPT="$P/src/visualisation/videos_final_mm.py"
elif [ -f "$P/src/visualization/videos_final_mm.py" ]; then
    SCRIPT="$P/src/visualization/videos_final_mm.py"
else
    echo "FATAL: videos_final_mm.py not found in either visualisation or visualization"
    exit 1
fi
echo "Script: $SCRIPT"

CKPT="$P/checkpoints/final_mm_nuscenes/safedag_mm.pt"
if [ ! -f "$CKPT" ]; then
    echo "FATAL: SafeDAG-MM checkpoint not found at $CKPT"
    exit 1
fi
echo "Checkpoint: $CKPT"

python -u "$SCRIPT" \
    --data_root     /data/public/Nuscenes/v1.0-trainval \
    --version       v1.0-trainval \
    --checkpoint    "$CKPT" \
    --n_scan        80 \
    --n_videos      15 \
    --safety_radius 4.0 \
    --output_subdir final_safedag_mm_videos \
    --device        auto

echo ""
echo "============================================================"
echo "  Done: $(date)"
echo "  Videos: $P/outputs/thesis_figures/final_safedag_mm_videos/"
echo "============================================================"
