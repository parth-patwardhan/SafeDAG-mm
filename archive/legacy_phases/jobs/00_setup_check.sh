#!/bin/bash
#SBATCH --job-name=setup_check
#SBATCH --output=/no_backups/d1551/d1551/logs/setup_%j.out
#SBATCH --error=/no_backups/d1551/d1551/logs/setup_%j.err
#SBATCH --time=00:20:00
#SBATCH --partition=stud
#SBATCH --qos=interactive
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2

PROJECT=/no_backups/d1551/d1551
mkdir -p $PROJECT/logs

echo "================================================"
echo "Cluster Setup Check - $(date)"
echo "Node: $(hostname)"
echo "================================================"

cd $PROJECT
source $PROJECT/env/bin/activate

echo ""
echo "-- Python and GPU --"
python -c "
import torch, sys
print('Python:', sys.version.split()[0])
print('PyTorch:', torch.__version__)
print('CUDA:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print('VRAM:', round(gb,1), 'GB')
"

echo ""
echo "-- Packages --"
python -c "
pkgs = ['torch','numpy','pandas','matplotlib','tqdm','sklearn','nuscenes']
for p in pkgs:
    try:
        m = __import__(p)
        v = getattr(m,'__version__','ok')
        print('  OK  ', p, v)
    except ImportError:
        print('  MISS', p, 'not installed - run: pip install', p)
"

echo ""
echo "-- nuScenes quick load test --"
python -c "
from nuscenes.nuscenes import NuScenes
nusc = NuScenes(version='v1.0-trainval',
                dataroot='/data/public/Nuscenes',
                verbose=False)
print('nuScenes OK:', len(nusc.scene), 'scenes,', len(nusc.sample), 'samples')
"

echo ""
echo "-- Challenger dataset check --"
python -c "
import os
paths = [
    '/data/public/Challenger/data/advnusc',
    '/data/public/Challenger/data/advnusc_escape',
    '/data/public/Challenger/data/advnusc_escape_55',
]
for p in paths:
    if os.path.exists(p):
        n = len(os.listdir(p))
        print('  FOUND', p, '(', n, 'items)')
    else:
        print('  MISS ', p)
"

echo ""
echo "-- src files syntax check --"
python -c "
import ast, os
src = '$PROJECT/src'
files = []
for root, dirs, fs in os.walk(src):
    for f in fs:
        if f.endswith('.py') and '__pycache__' not in root:
            files.append(os.path.join(root, f))
files.sort()
all_ok = True
for f in files:
    try:
        ast.parse(open(f).read())
        print('  OK ', f.replace(src+'/',''))
    except SyntaxError as e:
        print('  ERR', f.replace(src+'/',''), str(e))
        all_ok = False
print('All syntax OK' if all_ok else 'SYNTAX ERRORS FOUND - fix before training')
"

echo ""
echo "-- Disk space --"
df -h $PROJECT

echo "================================================"
echo "Done - $(date)"
echo "Next: sbatch jobs/01_test_model.sh"
echo "================================================"
