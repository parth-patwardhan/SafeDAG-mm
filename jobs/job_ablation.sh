#!/bin/bash
#SBATCH --job-name=mm_ablate
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=/no_backups/d1551/d1551/logs/mm_ablate_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/mm_ablate_%j.err
set -euo pipefail
P=/no_backups/d1551/d1551
cd "$P"
source "$P/env/bin/activate" 2>/dev/null || source /no_backups/d1551/.pyenv/versions/3.12.12/envs/venv/bin/activate
module load cuda 2>/dev/null || true
python -c "import shapely" 2>/dev/null || pip install shapely --quiet
python -u "$P/results/v2_1pt0/pipeline_ablation.py" \
  --mm_checkpoint       "$P/checkpoints/final_mm_nuscenes/safedag_mm.pt" \
  --baseline_checkpoint "$P/checkpoints/final_nuscenes_comparison/baseline.pt" \
  --clean_cache "$P/data/adversarial_cache/final_mm_nuscenes/base_with_road.pkl" \
  --adv_cache   "$P/data/adversarial_cache/final_mm_nuscenes/adv_val.pkl" \
  --output_json "$P/results/v2_1pt0/pipeline_on_baseline.json" \
  --safety_radius 4.0 --device auto
echo "DONE ablation $(date)"
