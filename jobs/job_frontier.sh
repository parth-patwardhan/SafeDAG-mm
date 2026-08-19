#!/bin/bash
#SBATCH --job-name=frontier
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=/no_backups/d1551/d1551/logs/frontier_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/frontier_%j.err
set -euo pipefail
P=/no_backups/d1551/d1551
cd "$P"
source "$P/env/bin/activate" 2>/dev/null || source /no_backups/d1551/.pyenv/versions/3.12.12/envs/venv/bin/activate
module load cuda 2>/dev/null || true
python -c "import shapely" 2>/dev/null || pip install shapely --quiet
python -u "$P/results/v2_1pt0/frontier_sweep.py" \
  --checkpoint  "$P/checkpoints/final_mm_nuscenes/safedag_mm.pt" \
  --clean_cache "$P/data/adversarial_cache/final_mm_nuscenes/base_with_road.pkl" \
  --adv_cache   "$P/data/adversarial_cache/final_mm_nuscenes/adv_val.pkl" \
  --output_json "$P/results/v2_1pt0/frontier_sweep.json" \
  --radii 0,1,2,3,3.5,4,4.5,5 --max_clean 3000 --max_adv 0 --device auto
echo "DONE frontier $(date)"
