#!/bin/bash
#SBATCH --job-name=cf_C
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=/no_backups/d1551/d1551/logs/cf_C_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/cf_C_%j.err
set -euo pipefail
P=/no_backups/d1551/d1551; cd "$P"
source "$P/env/bin/activate" 2>/dev/null || source /no_backups/d1551/.pyenv/versions/3.12.12/envs/venv/bin/activate
module load cuda 2>/dev/null || true
python -c "import shapely" 2>/dev/null || pip install shapely --quiet
EV="$P/src/evaluation/evaluate_safedag_mm.py"
echo "### CC (Chl->Chl) confidence-first ###"
python -u "$EV" --checkpoint "$P/checkpoints/final_mm_challenger/safedag_mm.pt" \
  --clean_cache "$P/data/adversarial_cache/final_mm_challenger/base_with_road.pkl" \
  --adv_cache   "$P/data/adversarial_cache/final_mm_challenger/adv_val.pkl" \
  --output_json "$P/results/v2_1pt0/eval_mm_CC_cf.json" --batch_size 64 --device auto
echo "### CN (Chl->nuS) confidence-first ###"
python -u "$EV" --checkpoint "$P/checkpoints/final_mm_challenger/safedag_mm.pt" \
  --clean_cache "$P/data/adversarial_cache/final_mm_nuscenes/base_with_road.pkl" \
  --adv_cache   "$P/data/adversarial_cache/final_mm_nuscenes/adv_val.pkl" \
  --output_json "$P/results/v2_1pt0/eval_mm_CN_cf.json" --batch_size 64 --device auto
echo "DONE cf_C $(date)"
