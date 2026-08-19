#!/bin/bash
#SBATCH --job-name=cf_abl
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=/no_backups/d1551/d1551/logs/cf_abl_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/cf_abl_%j.err
set -euo pipefail
P=/no_backups/d1551/d1551; cd "$P"
source "$P/env/bin/activate" 2>/dev/null || source /no_backups/d1551/.pyenv/versions/3.12.12/envs/venv/bin/activate
module load cuda 2>/dev/null || true
python -c "import shapely" 2>/dev/null || pip install shapely --quiet
python -u "$P/src/evaluation/ablate_pipeline.py" \
  --output_dir "$P/results/v2_1pt0/ablation_cf" \
  --ckpt_nuscenes   "$P/checkpoints/final_mm_nuscenes/safedag_mm.pt" \
  --ckpt_challenger "$P/checkpoints/final_mm_challenger/safedag_mm.pt" \
  --nuscenes_base  "$P/data/adversarial_cache/final_mm_nuscenes/base_with_road.pkl" \
  --nuscenes_adv   "$P/data/adversarial_cache/final_mm_nuscenes/adv_val.pkl" \
  --challenger_base "$P/data/adversarial_cache/final_mm_challenger/base_with_road.pkl" \
  --challenger_adv  "$P/data/adversarial_cache/final_mm_challenger/adv_val.pkl" \
  --batch_size 64 --safety_radius 4.0 --device auto
cp -f "$P/results/v2_1pt0/ablation_cf/ablation_results.json" "$P/results/v2_1pt0/ablation_cf.json"
echo "DONE cf_abl $(date)"
