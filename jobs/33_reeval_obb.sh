#!/bin/bash
#SBATCH --job-name=reeval_obb_v2
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --mem=24G
#SBATCH --output=/no_backups/d1551/d1551/logs/reeval_obb_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/reeval_obb_%j.err

# ─────────────────────────────────────────────────────────────────────────────
# Re-evaluate SafeDAG-LSTM with OBB-aware hard safety projection v2.
# No retraining. Reports point_col% (lenient) and obb_col% (strict) side by side
# on both clean and adversarial caches, for both nuScenes and Challenger.
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

PROJECT_DIR=/no_backups/d1551/d1551
cd "$PROJECT_DIR"

echo "=============================================================="
echo "  Re-eval with OBB hard safety v2"
echo "  Started: $(date)"
echo "  Host   : $(hostname)"
echo "  GPU    : $(nvidia-smi --query-gpu=name --format=csv,noheader || echo none)"
echo "=============================================================="

# Env activation (matches your existing pipeline)
source "$PROJECT_DIR/env/bin/activate" 2>/dev/null || \
    source /no_backups/d1551/.pyenv/versions/3.12.12/envs/venv/bin/activate
module load cuda 2>/dev/null || true

# Make sure shapely is available; install into the venv if missing.
python -c "import shapely" 2>/dev/null || pip install shapely --quiet

mkdir -p "$PROJECT_DIR/results"
mkdir -p "$PROJECT_DIR/logs"

# ─── nuScenes ───────────────────────────────────────────────────────────────
echo ""
echo "── nuScenes re-evaluation ──────────────────────────────────────────────"
python "$PROJECT_DIR/src/evaluation/evaluate_hard_safety_v2.py" \
    --checkpoint   "$PROJECT_DIR/checkpoints/final_nuscenes/safedag.pt" \
    --clean_cache  "$PROJECT_DIR/data/adversarial_cache/nuscenes/nuscenes_train_base.pkl" \
    --adv_cache    "$PROJECT_DIR/data/adversarial_cache/nuscenes/nuscenes_train_adversarial.pkl" \
    --output_json  "$PROJECT_DIR/results/hard_safety_v2_nuscenes.json" \
    --safety_radius 4.0 \
    --point_radius  2.5 \
    --max_iters     24 \
    --shift_step    0.25 \
    --max_samples   0 \
    --device        auto

# ─── Challenger ─────────────────────────────────────────────────────────────
echo ""
echo "── Challenger re-evaluation ───────────────────────────────────────────"
python "$PROJECT_DIR/src/evaluation/evaluate_hard_safety_v2.py" \
    --checkpoint   "$PROJECT_DIR/checkpoints/final_challenger/safedag.pt" \
    --clean_cache  "$PROJECT_DIR/data/adversarial_cache/challenger_advnusc/challenger_advnusc_base.pkl" \
    --adv_cache    "$PROJECT_DIR/data/adversarial_cache/challenger_advnusc/challenger_advnusc_adv_val.pkl" \
    --output_json  "$PROJECT_DIR/results/hard_safety_v2_challenger.json" \
    --safety_radius 4.0 \
    --point_radius  2.5 \
    --max_iters     24 \
    --shift_step    0.25 \
    --max_samples   0 \
    --device        auto

echo ""
echo "=============================================================="
echo "  Done: $(date)"
echo "  Results:"
echo "    $PROJECT_DIR/results/hard_safety_v2_nuscenes.json"
echo "    $PROJECT_DIR/results/hard_safety_v2_challenger.json"
echo "=============================================================="
