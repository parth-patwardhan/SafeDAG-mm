#!/bin/bash
#SBATCH --job-name=mm_eval
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=/no_backups/d1551/d1551/logs/42_eval_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/42_eval_%j.err

# ─────────────────────────────────────────────────────────────────────
# Phase 3: full evaluation matrix of SafeDAG-MM.
#
#   Trained on  ×  Tested on  ×  Split           Result file
#   ─────────────────────────────────────────────
#   nuScenes      nuScenes       clean / adv     eval_mm_NN.json
#   nuScenes      Challenger     clean / adv     eval_mm_NC.json   (cross-dataset)
#   Challenger    Challenger     clean / adv     eval_mm_CC.json
#   Challenger    nuScenes       clean / adv     eval_mm_CN.json   (cross-dataset)
#
# Pipeline per sample: K=6 predictions → OBB projection → kinematic smoother →
# feasibility filter selects best mode. Reports ADE/FDE/collision%/feasibility%.
# ─────────────────────────────────────────────────────────────────────

set -euo pipefail

P=/no_backups/d1551/d1551
cd "$P"

echo "============================================================"
echo "  Phase 3/3 — SafeDAG-MM full evaluation matrix"
echo "  Started: $(date)"
echo "============================================================"

source "$P/env/bin/activate" 2>/dev/null || \
    source /no_backups/d1551/.pyenv/versions/3.12.12/envs/venv/bin/activate
module load cuda 2>/dev/null || true

python -c "import shapely" 2>/dev/null || pip install shapely --quiet

mkdir -p "$P/logs" "$P/results"

CKPT_N="$P/checkpoints/final_mm_nuscenes/safedag_mm.pt"
CKPT_C="$P/checkpoints/final_mm_challenger/safedag_mm.pt"
NUS_BASE="$P/data/adversarial_cache/final_mm_nuscenes/base_with_road.pkl"
NUS_ADV="$P/data/adversarial_cache/final_mm_nuscenes/adv_val.pkl"
CHL_BASE="$P/data/adversarial_cache/final_mm_challenger/base_with_road.pkl"
CHL_ADV="$P/data/adversarial_cache/final_mm_challenger/adv_val.pkl"

# Sanity check
for f in "$CKPT_N" "$CKPT_C" "$NUS_BASE" "$NUS_ADV" "$CHL_BASE" "$CHL_ADV"; do
    if [ ! -f "$f" ]; then
        echo "FATAL: missing $f"
        exit 1
    fi
done

# ── 1. Trained on nuScenes, tested on nuScenes ─────────────────────
echo ""
echo "── 1/4  nuScenes -> nuScenes ─────────────────────────────────"
python -u "$P/src/evaluation/evaluate_safedag_mm.py" \
    --checkpoint    "$CKPT_N" \
    --clean_cache   "$NUS_BASE" \
    --adv_cache     "$NUS_ADV" \
    --output_json   "$P/results/eval_mm_NN.json" \
    --batch_size    64 \
    --device        auto

# ── 2. Trained on nuScenes, tested on Challenger (cross) ───────────
echo ""
echo "── 2/4  nuScenes -> Challenger (cross-dataset) ───────────────"
python -u "$P/src/evaluation/evaluate_safedag_mm.py" \
    --checkpoint    "$CKPT_N" \
    --clean_cache   "$CHL_BASE" \
    --adv_cache     "$CHL_ADV" \
    --output_json   "$P/results/eval_mm_NC.json" \
    --batch_size    64 \
    --device        auto

# ── 3. Trained on Challenger, tested on Challenger ─────────────────
echo ""
echo "── 3/4  Challenger -> Challenger ─────────────────────────────"
python -u "$P/src/evaluation/evaluate_safedag_mm.py" \
    --checkpoint    "$CKPT_C" \
    --clean_cache   "$CHL_BASE" \
    --adv_cache     "$CHL_ADV" \
    --output_json   "$P/results/eval_mm_CC.json" \
    --batch_size    64 \
    --device        auto

# ── 4. Trained on Challenger, tested on nuScenes (cross) ───────────
echo ""
echo "── 4/4  Challenger -> nuScenes (cross-dataset) ───────────────"
python -u "$P/src/evaluation/evaluate_safedag_mm.py" \
    --checkpoint    "$CKPT_C" \
    --clean_cache   "$NUS_BASE" \
    --adv_cache     "$NUS_ADV" \
    --output_json   "$P/results/eval_mm_CN.json" \
    --batch_size    64 \
    --device        auto

echo ""
echo "============================================================"
echo "  Evaluation done: $(date)"
echo ""
echo "  Result files:"
ls -la "$P/results/"eval_mm_*.json
echo ""
echo "  Inspect with:"
echo "    for f in $P/results/eval_mm_*.json; do echo === \$f ===; cat \$f; done"
echo "============================================================"
