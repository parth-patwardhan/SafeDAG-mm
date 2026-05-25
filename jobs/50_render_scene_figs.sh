#!/bin/bash
#SBATCH --job-name=mm_scenefigs
#SBATCH --output=/no_backups/d1551/d1551/logs/scenefigs_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/scenefigs_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4

set -euo pipefail

P=/no_backups/d1551/d1551
cd "$P"

echo "============================================================"
echo "  Render 5 real-scene figures (600 DPI)"
echo "  Started: $(date) on $(hostname)"
echo "============================================================"

source "$P/env/bin/activate" 2>/dev/null || \
    source /no_backups/d1551/.pyenv/versions/3.12.12/envs/venv/bin/activate
module load cuda 2>/dev/null || true
python -c "import shapely, PIL" 2>/dev/null || pip install shapely pillow --quiet

if [ -f "$P/src/visualisation/render_scene_figures.py" ]; then
    SCRIPT="$P/src/visualisation/render_scene_figures.py"
elif [ -f "$P/src/visualization/render_scene_figures.py" ]; then
    SCRIPT="$P/src/visualization/render_scene_figures.py"
else
    echo "FATAL: render_scene_figures.py not found"; exit 1
fi
echo "Script: $SCRIPT"

python -u "$SCRIPT" \
    --data_root     /data/public/Nuscenes/v1.0-trainval \
    --checkpoint    "$P/checkpoints/final_mm_nuscenes/safedag_mm.pt" \
    --output_dir    "$P/outputs/thesis_figures/05_qualitative_scenes" \
    --n_scan        60 \
    --n_figures     5 \
    --device        auto

echo ""
echo "Done. Figures in: $P/outputs/thesis_figures/05_qualitative_scenes/"
