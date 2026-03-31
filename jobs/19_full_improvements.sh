#!/bin/bash
#SBATCH --job-name=full_improvements
#SBATCH --output=/no_backups/d1551/d1551/logs/full_improvements_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/full_improvements_%j.err
#SBATCH --time=48:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=st188889@stud.uni-stuttgart.de

set -e   # abort on first error

echo "============================================================"
echo "  Full Thesis Improvements Pipeline"
echo "  Node: $(hostname)"
echo "  GPU:  $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'none')"
echo "  Time: $(date)"
echo "============================================================"

P=/no_backups/d1551/d1551
cd "$P" && source "$P/env/bin/activate"

mkdir -p "$P/logs"

# ── Step 1: Retrain all 5 models on Challenger (3 seeds) ─────────────────────
echo ""
echo "════════════════════════════════════════"
echo "  Step 1/6 — Train (Challenger, 3 seeds)"
echo "════════════════════════════════════════"
python -u src/training/train_comparison_v2.py \
    --dataset_name final_challenger \
    --seeds 42 43 44 \
    --batch_size 64 \
    --hidden_dim 128 \
    --num_workers 8 \
    --device auto

# ── Step 2: Retrain all 5 models on nuScenes (3 seeds) ───────────────────────
echo ""
echo "════════════════════════════════════════"
echo "  Step 2/6 — Train (nuScenes, 3 seeds)"
echo "════════════════════════════════════════"
python -u src/training/train_comparison_v2.py \
    --dataset_name final_nuscenes \
    --seeds 42 43 44 \
    --batch_size 64 \
    --hidden_dim 128 \
    --num_workers 8 \
    --device auto

# ── Step 3: Comprehensive evaluation on Challenger ───────────────────────────
echo ""
echo "════════════════════════════════════════"
echo "  Step 3/6 — Eval (Challenger)"
echo "════════════════════════════════════════"
python -u src/evaluation/comprehensive_eval.py \
    --dataset_name final_challenger \
    --n_bootstrap 3 \
    --K 6

# ── Step 4: Comprehensive evaluation on nuScenes ─────────────────────────────
echo ""
echo "════════════════════════════════════════"
echo "  Step 4/6 — Eval (nuScenes)"
echo "════════════════════════════════════════"
python -u src/evaluation/comprehensive_eval.py \
    --dataset_name final_nuscenes \
    --n_bootstrap 3 \
    --K 6

# ── Step 5: Pareto plot ───────────────────────────────────────────────────────
echo ""
echo "════════════════════════════════════════"
echo "  Step 5/6 — Pareto plot"
echo "════════════════════════════════════════"
python -u src/visualization/pareto_plot.py

# ── Step 6: Best qualitative scenes ──────────────────────────────────────────
echo ""
echo "════════════════════════════════════════"
echo "  Step 6/6 — Select best scenes"
echo "════════════════════════════════════════"
python -u src/visualization/select_best_scenes.py --n_scenes 6 --dpi 200

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "  Pipeline complete: $(date)"
echo ""
echo "  Key outputs:"
echo "    results/final_challenger_comprehensive.json"
echo "    results/final_nuscenes_comprehensive.json"
echo "    results/final_challenger_comprehensive.tex"
echo "    results/final_nuscenes_comprehensive.tex"
echo "    outputs/thesis_figures/pareto_plot_combined.png"
echo "    outputs/thesis_figures/best_scenes_grid.png"
echo "    outputs/thesis_figures/best_scenes/"
echo "============================================================"
