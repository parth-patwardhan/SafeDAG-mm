#!/bin/bash
#SBATCH --job-name=mm_seed
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --output=/no_backups/d1551/d1551/logs/mm_seed_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/mm_seed_%j.err
# Train SafeDAG-MM on nuScenes for a given seed, REUSING the existing
# final_mm_nuscenes cache (symlinked) so data/config is identical to seed 42;
# only init + minibatch order vary. Checkpoint is written under results/v2_1pt0/
# (dataset_name=mm_nuscenes_s<seed>, whose checkpoints/ dir is symlinked there),
# so the thesis checkpoint checkpoints/final_mm_nuscenes/safedag_mm.pt is NEVER
# touched.  Usage:  sbatch job_train_seed.sh <SEED>
set -euo pipefail
SEED="${1:?usage: job_train_seed.sh <SEED>}"
P=/no_backups/d1551/d1551
cd "$P"
source "$P/env/bin/activate" 2>/dev/null || source /no_backups/d1551/.pyenv/versions/3.12.12/envs/venv/bin/activate
module load cuda 2>/dev/null || true
python -c "import shapely" 2>/dev/null || pip install shapely --quiet

echo "===== train SafeDAG-MM nuScenes seed=$SEED on $(hostname) $(date) ====="
# fail loud if the symlinked cache is missing
for f in base_with_road.pkl adv_train.pkl adv_val.pkl; do
  test -e "$P/data/adversarial_cache/mm_nuscenes_s$SEED/$f" || { echo "FATAL missing cache $f"; exit 1; }
done

python -u "$P/src/training/train_safedag_mm.py" \
    --data_root    /data/public/Nuscenes/v1.0-trainval \
    --version      v1.0-trainval \
    --dataset_name mm_nuscenes_s$SEED \
    --epochs       150 \
    --patience     15 \
    --batch_size   128 \
    --hidden_dim   128 \
    --num_modes    6 \
    --num_workers  0 \
    --seed         "$SEED" \
    --device       auto

echo "===== done seed=$SEED $(date) ; ckpt: ====="
ls -l "$P/results/v2_1pt0/seed$SEED/safedag_mm.pt"
