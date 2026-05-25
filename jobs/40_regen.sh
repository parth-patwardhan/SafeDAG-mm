#!/bin/bash
#SBATCH --job-name=mm_regen
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --output=/no_backups/d1551/d1551/logs/40_regen_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/40_regen_%j.err

# ─────────────────────────────────────────────────────────────────────
# Phase 1: regenerate adversarial caches from scratch.
# Wipes any existing pickles under final_mm_nuscenes and final_mm_challenger
# and re-runs extraction + adversarial generation from the raw datasets.
# ─────────────────────────────────────────────────────────────────────

set -euo pipefail

P=/no_backups/d1551/d1551
cd "$P"

echo "============================================================"
echo "  Phase 1/3 — Regenerate caches from scratch"
echo "  Started: $(date)"
echo "  Host:    $(hostname)"
echo "============================================================"

source "$P/env/bin/activate" 2>/dev/null || \
    source /no_backups/d1551/.pyenv/versions/3.12.12/envs/venv/bin/activate
module load cuda 2>/dev/null || true

python -c "import shapely" 2>/dev/null || pip install shapely --quiet

mkdir -p "$P/logs"

# ── 1. Wipe old caches ─────────────────────────────────────────────
echo ""
echo "Wiping old caches for the fresh runs..."
rm -rf "$P/data/adversarial_cache/final_mm_nuscenes"
rm -rf "$P/data/adversarial_cache/final_mm_challenger"
echo "  done. Will be regenerated below."

# ── 2. Regenerate nuScenes ─────────────────────────────────────────
echo ""
echo "── Regenerating nuScenes (full v1.0-trainval) ────────────────"
python -u "$P/src/training/train_safedag_mm.py" \
    --data_root  /data/public/Nuscenes/v1.0-trainval \
    --version    v1.0-trainval \
    --dataset_name final_mm_nuscenes \
    --epochs     1 \
    --patience   1 \
    --batch_size 4 \
    --device     auto

# (epochs=1 here just triggers extraction + adv-gen and writes the caches;
#  proper training happens in Phase 2.)

# ── 3. Regenerate Challenger ───────────────────────────────────────
echo ""
echo "── Regenerating Challenger ────────────────────────────────────"
python -u "$P/src/training/train_safedag_mm.py" \
    --data_root  /data/public/Challenger/data/advnusc \
    --version    v1.0-trainval \
    --dataset_name final_mm_challenger \
    --epochs     1 \
    --patience   1 \
    --batch_size 4 \
    --device     auto

# ── 4. Summary ─────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "  Regen done: $(date)"
echo ""
echo "  nuScenes cache:"
ls -la "$P/data/adversarial_cache/final_mm_nuscenes/" || true
echo ""
echo "  Challenger cache:"
ls -la "$P/data/adversarial_cache/final_mm_challenger/" || true
echo ""
echo "  Next: sbatch jobs/41_train_mm.sh"
echo "============================================================"
