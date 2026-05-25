#!/bin/bash
#SBATCH --job-name=adv_figures
#SBATCH --partition=stud
#SBATCH --qos=batch
#SBATCH --time=00:20:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --output=/no_backups/d1551/d1551/logs/adv_figures_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/adv_figures_%j.err

echo "===  Adversarial figure generation  ==="
echo "Node: $(hostname)   Job: $SLURM_JOB_ID"
date

mkdir -p /no_backups/d1551/d1551/logs

source /no_backups/d1551/d1551/env/bin/activate

python /no_backups/d1551/d1551/src/visualisation/generate_adversarial_figures.py

echo "=== Done ==="
date
