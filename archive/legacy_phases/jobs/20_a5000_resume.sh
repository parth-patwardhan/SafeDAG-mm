#!/bin/bash
#SBATCH --job-name=a5000_resume
#SBATCH --output=/no_backups/d1551/d1551/logs/a5000_resume_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/a5000_resume_%j.err
#SBATCH --time=24:00:00
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --exclude=linse2,linse3,linse9,linse10
#SBATCH --mem=128G
#SBATCH --cpus-per-task=16
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=st188889@stud.uni-stuttgart.de

set -e

echo "============================================================"
echo "  A5000 Resume Pipeline"
echo "  Node: $(hostname)"
echo "  GPU:  $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)"
echo "  Time: $(date)"
echo "============================================================"

P=/no_backups/d1551/d1551
cd "$P" && source "$P/env/bin/activate"

CKPT_C="$P/checkpoints/final_challenger_comparison"
CKPT_N="$P/checkpoints/final_nuscenes_comparison"

# ── Helper: check if all 3 seeds + best exist for a model ────────────────────
all_seeds_done() {
    local dir=$1 model=$2
    [[ -f "$dir/${model}.pt" && -f "$dir/${model}_seed42.pt" && \
       -f "$dir/${model}_seed43.pt" && -f "$dir/${model}_seed44.pt" ]]
}

# ── Step 1: Challenger (skip entirely — all 5 models fully done) ─────────────
echo ""
echo "════════════════════════════════════════"
echo "  Step 1/6 — Challenger training"
echo "════════════════════════════════════════"

for model in baseline calstm trajectronpp qcnet safedag; do
    if all_seeds_done "$CKPT_C" "$model"; then
        echo "  [SKIP] $model (challenger) — all seeds already saved"
    else
        echo "  [RUN]  $model (challenger) — missing checkpoints, retraining"
        python -u src/training/train_comparison_v2.py \
            --dataset_name final_challenger \
            --seeds 42 43 44 \
            --models "$model" \
            --batch_size 64 --hidden_dim 128 --num_workers 16 --device auto
    fi
done

# ── Step 2: nuScenes (skip completed models) ──────────────────────────────────
echo ""
echo "════════════════════════════════════════"
echo "  Step 2/6 — nuScenes training"
echo "════════════════════════════════════════"

for model in baseline calstm trajectronpp qcnet safedag; do
    if all_seeds_done "$CKPT_N" "$model"; then
        echo "  [SKIP] $model (nuscenes) — all seeds already saved"
    else
        echo "  [RUN]  $model (nuscenes) — retraining missing seeds"
        python -u src/training/train_comparison_v2.py \
            --dataset_name final_nuscenes \
            --seeds 42 43 44 \
            --models "$model" \
            --batch_size 64 --hidden_dim 128 --num_workers 16 --device auto
    fi
done

# ── Steps 3–6: Eval + plots (always run to regenerate clean outputs) ──────────
echo ""
echo "════════════════════════════════════════"
echo "  Step 3/6 — Eval (Challenger)"
echo "════════════════════════════════════════"
python -u src/evaluation/comprehensive_eval.py \
    --dataset_name final_challenger --n_bootstrap 3 --K 6

echo ""
echo "════════════════════════════════════════"
echo "  Step 4/6 — Eval (nuScenes)"
echo "════════════════════════════════════════"
python -u src/evaluation/comprehensive_eval.py \
    --dataset_name final_nuscenes --n_bootstrap 3 --K 6

echo ""
echo "════════════════════════════════════════"
echo "  Step 5/6 — Pareto plot"
echo "════════════════════════════════════════"
python -u src/visualization/pareto_plot.py

echo ""
echo "════════════════════════════════════════"
echo "  Step 6/6 — Best scenes grid"
echo "════════════════════════════════════════"
python -u src/visualization/select_best_scenes.py --n_scenes 6 --dpi 200

echo ""
echo "============================================================"
echo "  ALL DONE: $(date)"
echo "  Key outputs:"
echo "    results/final_challenger_comprehensive.json + .tex"
echo "    results/final_nuscenes_comprehensive.json + .tex"
echo "    outputs/thesis_figures/pareto_plot_combined.png"
echo "    outputs/thesis_figures/best_scenes_grid.png"
echo "============================================================"
