#!/bin/bash
#SBATCH --job-name=safe_vids
#SBATCH --output=/no_backups/d1551/d1551/logs/safe_vids_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/safe_vids_%j.err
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
echo "Safe-path videos with OBB hard projection v2"
echo "Started: $(date)"
echo "Host   : $(hostname)"
echo "============================================================"

source "$P/env/bin/activate" 2>/dev/null || \
    source /no_backups/d1551/.pyenv/versions/3.12.12/envs/venv/bin/activate
module load cuda 2>/dev/null || true

# Make sure shapely + pillow are present
python -c "import shapely, PIL" 2>/dev/null || \
    pip install shapely pillow --quiet

# Detect actual visual dir name (visualisation vs visualization)
if [ -f "$P/src/visualisation/videos_final_v2.py" ]; then
    SCRIPT="$P/src/visualisation/videos_final_v2.py"
elif [ -f "$P/src/visualization/videos_final_v2.py" ]; then
    SCRIPT="$P/src/visualization/videos_final_v2.py"
else
    echo "FATAL: videos_final_v2.py not found in either src/visualisation/ or src/visualization/"
    exit 1
fi
echo "Using script: $SCRIPT"

# Detect checkpoint
if [ -f "$P/checkpoints/final_nuscenes/safedag.pt" ]; then
    CKPT="$P/checkpoints/final_nuscenes/safedag.pt"
elif [ -f "$P/checkpoints/final_nuscenes_comparison/safedag.pt" ]; then
    CKPT="$P/checkpoints/final_nuscenes_comparison/safedag.pt"
else
    echo "FATAL: no SafeDAG checkpoint found"
    exit 1
fi
echo "Using checkpoint: $CKPT"

python -u "$SCRIPT" \
    --data_root     /data/public/Nuscenes/v1.0-trainval \
    --version       v1.0-trainval \
    --checkpoint    "$CKPT" \
    --n_scan        80 \
    --n_videos      15 \
    --safety_radius 4.0 \
    --max_iters     40 \
    --shift_step    0.3 \
    --output_subdir final_safe_videos_v2 \
    --device        auto

echo ""
echo "============================================================"
echo "Done: $(date)"
echo "Videos: $P/outputs/thesis_figures/final_safe_videos_v2/"
echo "============================================================"
