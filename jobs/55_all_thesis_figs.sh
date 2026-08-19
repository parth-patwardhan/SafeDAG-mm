#!/bin/bash
#SBATCH --job-name=mm_allfigs
#SBATCH --output=/no_backups/d1551/d1551/logs/allfigs_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/allfigs_%j.err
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
echo "  Thesis figures pipeline (all three)"
echo "  Started: $(date) on $(hostname)"
echo "============================================================"

source "$P/env/bin/activate" 2>/dev/null || \
    source /no_backups/d1551/.pyenv/versions/3.12.12/envs/venv/bin/activate
module load cuda 2>/dev/null || true
python -c "import shapely, PIL" 2>/dev/null || pip install shapely pillow --quiet

CKPT="$P/checkpoints/final_mm_nuscenes/safedag_mm.pt"
DATA="/data/public/Nuscenes/v1.0-trainval"

# Detect viz dir
VIZ="$P/src/visualization"
[ -d "$P/src/visualisation" ] && VIZ="$P/src/visualisation"

echo ""
echo "── 1/3  Real-scene BEV figures (5 scenes, 600 DPI) ──────────"
python -u "$VIZ/render_scene_figures.py" \
    --data_root "$DATA" --checkpoint "$CKPT" \
    --output_dir "$P/outputs/thesis_figures/05_qualitative_scenes" \
    --n_scan 60 --n_figures 5 --device auto

echo ""
echo "── 2/3  Time-strip rollouts (3 scenes, 4 panels each) ───────"
python -u "$VIZ/render_time_strip.py" \
    --data_root "$DATA" --checkpoint "$CKPT" \
    --output_dir "$P/outputs/thesis_figures/06_time_strips" \
    --n_scan 40 --n_figures 3 --device auto

echo ""
echo "── 3/3  Before/after adversarial comparison (3 scenes) ──────"
python -u "$VIZ/render_adv_before_after.py" \
    --data_root "$DATA" --checkpoint "$CKPT" \
    --output_dir "$P/outputs/thesis_figures/07_before_after" \
    --n_scan 40 --n_figures 3 --device auto

echo ""
echo "============================================================"
echo "  All figures done: $(date)"
echo ""
echo "  05_qualitative_scenes/:"
ls -la "$P/outputs/thesis_figures/05_qualitative_scenes/" 2>/dev/null | head -10
echo ""
echo "  06_time_strips/:"
ls -la "$P/outputs/thesis_figures/06_time_strips/" 2>/dev/null | head -10
echo ""
echo "  07_before_after/:"
ls -la "$P/outputs/thesis_figures/07_before_after/" 2>/dev/null | head -10
echo "============================================================"
