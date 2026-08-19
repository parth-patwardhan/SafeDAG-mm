#!/bin/bash
#SBATCH --job-name=ts_NN
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=/no_backups/d1551/d1551/logs/ts_NN_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/ts_NN_%j.err
set -euo pipefail
P=/no_backups/d1551/d1551
cd "$P"
source "$P/env/bin/activate" 2>/dev/null || source /no_backups/d1551/.pyenv/versions/3.12.12/envs/venv/bin/activate
module load cuda 2>/dev/null || true
python -c "import shapely" 2>/dev/null || pip install shapely --quiet

CKPT="$P/checkpoints/final_mm_nuscenes/safedag_mm.pt"
BASE="$P/data/adversarial_cache/final_mm_nuscenes/base_with_road.pkl"
ADV="$P/data/adversarial_cache/final_mm_nuscenes/adv_val.pkl"
S="$P/results/v2_1pt0/evaluate_twostage.py"

echo "===== CV two-stage, route NN (with paired oracle) ====="
python -u "$S" --checkpoint "$CKPT" --clean_cache "$BASE" --adv_cache "$ADV" \
  --output_json "$P/results/v2_1pt0/twostage_cv_NN.json" \
  --predictor cv --route NN --batch_size 64 --also_oracle --device auto

echo "===== LEARNED two-stage, route NN (with paired oracle) ====="
python -u "$S" --checkpoint "$CKPT" --clean_cache "$BASE" --adv_cache "$ADV" \
  --output_json "$P/results/v2_1pt0/twostage_learned_NN.json" \
  --predictor learned --route NN --batch_size 64 --also_oracle --device auto

echo "===== DONE NN $(date) ====="
