#!/bin/bash
#SBATCH --job-name=ev_seed
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=/no_backups/d1551/d1551/logs/ev_seed_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/ev_seed_%j.err
set -euo pipefail
SEED="${1:?usage: job_eval_seed.sh <SEED> <CKPT>}"; CKPT="${2:?need ckpt}"
P=/no_backups/d1551/d1551; cd "$P"
source "$P/env/bin/activate" 2>/dev/null || source /no_backups/d1551/.pyenv/versions/3.12.12/envs/venv/bin/activate
module load cuda 2>/dev/null || true
python -c "import shapely" 2>/dev/null || pip install shapely --quiet
python -u "$P/src/evaluation/evaluate_safedag_mm.py" \
  --checkpoint "$CKPT" \
  --clean_cache "$P/data/adversarial_cache/final_mm_nuscenes/base_with_road.pkl" \
  --adv_cache   "$P/data/adversarial_cache/final_mm_nuscenes/adv_val.pkl" \
  --output_json "$P/results/v2_1pt0/eval_seed${SEED}_NN.json" --batch_size 64 --device auto
echo "DONE eval seed=$SEED $(date)"
