#!/bin/bash
#SBATCH --job-name=ts_cross
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=/no_backups/d1551/d1551/logs/ts_cross_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/ts_cross_%j.err
set -euo pipefail
P=/no_backups/d1551/d1551
cd "$P"
source "$P/env/bin/activate" 2>/dev/null || source /no_backups/d1551/.pyenv/versions/3.12.12/envs/venv/bin/activate
module load cuda 2>/dev/null || true
python -c "import shapely" 2>/dev/null || pip install shapely --quiet

CKPT_N="$P/checkpoints/final_mm_nuscenes/safedag_mm.pt"
CKPT_C="$P/checkpoints/final_mm_challenger/safedag_mm.pt"
NUS_BASE="$P/data/adversarial_cache/final_mm_nuscenes/base_with_road.pkl"
NUS_ADV="$P/data/adversarial_cache/final_mm_nuscenes/adv_val.pkl"
CHL_BASE="$P/data/adversarial_cache/final_mm_challenger/base_with_road.pkl"
CHL_ADV="$P/data/adversarial_cache/final_mm_challenger/adv_val.pkl"
S="$P/results/v2_1pt0/evaluate_twostage.py"

run () { # route ckpt base adv
  echo "===== CV two-stage route $1 ====="
  python -u "$S" --checkpoint "$2" --clean_cache "$3" --adv_cache "$4" \
    --output_json "$P/results/v2_1pt0/twostage_cv_$1.json" \
    --predictor cv --route "$1" --batch_size 64 --also_oracle --device auto
}
# NC = train nuScenes / test Challenger ; CC = train Chl / test Chl ; CN = train Chl / test nuScenes
run NC "$CKPT_N" "$CHL_BASE" "$CHL_ADV"
run CC "$CKPT_C" "$CHL_BASE" "$CHL_ADV"
run CN "$CKPT_C" "$NUS_BASE" "$NUS_ADV"
echo "===== DONE cross $(date) ====="
