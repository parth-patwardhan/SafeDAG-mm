#!/bin/bash
#SBATCH --job-name=mm_ablate
#SBATCH --output=/no_backups/d1551/d1551/logs/ablate_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/ablate_%j.err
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
echo "  SafeDAG-MM pipeline-component ablation"
echo "  5 variants x 8 conditions = 40 evaluations"
echo "  Started: $(date) on $(hostname)"
echo "============================================================"

source "$P/env/bin/activate" 2>/dev/null || \
    source /no_backups/d1551/.pyenv/versions/3.12.12/envs/venv/bin/activate
module load cuda 2>/dev/null || true
python -c "import shapely" 2>/dev/null || pip install shapely --quiet

mkdir -p "$P/logs" "$P/results/ablation"

python -u "$P/src/evaluation/ablate_pipeline.py" \
    --output_dir    results/ablation \
    --batch_size    64 \
    --safety_radius 4.0 \
    --device        auto

echo ""
echo "============================================================"
echo "  Done: $(date)"
echo "  Results: $P/results/ablation/"
ls -la "$P/results/ablation/" 2>/dev/null
echo "============================================================"
