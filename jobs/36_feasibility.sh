#!/bin/bash
#SBATCH --job-name=feas_check
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --mem=24G
#SBATCH --output=/no_backups/d1551/d1551/logs/feas_check_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/feas_check_%j.err

set -euo pipefail

P=/no_backups/d1551/d1551
cd "$P"

echo "=============================================================="
echo "  Kinematic feasibility check (with smoother)"
echo "  Started: $(date)"
echo "=============================================================="

source "$P/env/bin/activate" 2>/dev/null || \
    source /no_backups/d1551/.pyenv/versions/3.12.12/envs/venv/bin/activate
module load cuda 2>/dev/null || true

python -c "import shapely" 2>/dev/null || pip install shapely --quiet

mkdir -p "$P/results" "$P/logs"

# ── nuScenes ────────────────────────────────────────────────────────────────
echo ""
echo "── nuScenes feasibility ────────────────────────────────────────────────"
python "$P/src/evaluation/feasibility_check.py" \
    --checkpoint   "$P/checkpoints/final_nuscenes/safedag.pt" \
    --clean_cache  "$P/data/adversarial_cache/nuscenes/nuscenes_train_base.pkl" \
    --adv_cache    "$P/data/adversarial_cache/nuscenes/nuscenes_train_adversarial.pkl" \
    --output_json  "$P/results/feasibility_nuscenes.json" \
    --safety_radius 4.0 \
    --device        auto

# ── Challenger ──────────────────────────────────────────────────────────────
echo ""
echo "── Challenger feasibility ──────────────────────────────────────────────"
python "$P/src/evaluation/feasibility_check.py" \
    --checkpoint   "$P/checkpoints/final_challenger/safedag.pt" \
    --clean_cache  "$P/data/adversarial_cache/challenger_advnusc/challenger_advnusc_base.pkl" \
    --adv_cache    "$P/data/adversarial_cache/challenger_advnusc/challenger_advnusc_adv_val.pkl" \
    --output_json  "$P/results/feasibility_challenger.json" \
    --safety_radius 4.0 \
    --device        auto

echo ""
echo "=============================================================="
echo "  Done: $(date)"
echo "  Results:"
echo "    $P/results/feasibility_nuscenes.json"
echo "    $P/results/feasibility_challenger.json"
echo "=============================================================="
