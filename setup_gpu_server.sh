#!/bin/bash
# =============================================================
# setup_gpu_server.sh
# Run this ONCE on the GPU node after salloc gives you a node
# =============================================================
# Usage:
#   bash setup_gpu_server.sh
# =============================================================

set -e

WORK_DIR="/no_backups/d1551"
REPO_URL="https://github.tik.uni-stuttgart.de/iss-theses/d1551.git"
PROJECT="$WORK_DIR/d1551"

echo ""
echo "============================================================"
echo " Phase 4 GPU Server Setup"
echo " Work dir : $WORK_DIR"
echo "============================================================"

# ── 1. Load CUDA module ──────────────────────────────────────
echo ""
echo "[1/6] Loading CUDA module..."
module load cuda
nvcc --version | head -1
echo "✅ CUDA loaded"

# ── 2. Clone the repo ────────────────────────────────────────
echo ""
echo "[2/6] Cloning thesis repository..."
cd "$WORK_DIR"
if [ -d "$PROJECT" ]; then
    echo "Repo already exists — pulling latest..."
    cd "$PROJECT"
    git pull origin master
else
    git clone "$REPO_URL"
    cd "$PROJECT"
fi
echo "✅ Repo ready at $PROJECT"

# ── 3. Create virtual environment ───────────────────────────
echo ""
echo "[3/6] Creating Python virtual environment..."
python3 -m venv env
source env/bin/activate
pip install --upgrade pip --quiet
echo "✅ venv created"

# ── 4. Install dependencies ──────────────────────────────────
echo ""
echo "[4/6] Installing PyTorch with CUDA support..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118 --quiet
echo "✅ PyTorch installed"

pip install nuscenes-devkit matplotlib numpy tqdm --quiet
echo "✅ All dependencies installed"

# ── 5. Verify GPU is accessible from Python ──────────────────
echo ""
echo "[5/6] Verifying GPU access..."
python3 -c "
import torch
print(f'PyTorch version : {torch.__version__}')
print(f'CUDA available  : {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU             : {torch.cuda.get_device_name(0)}')
    print(f'CUDA version    : {torch.version.cuda}')
    x = torch.randn(3, 3).cuda()
    print(f'Tensor on GPU   : {x.device}')
    print('✅ GPU fully working!')
else:
    print('❌ CUDA not available — check module load cuda')
"

# ── 6. Copy nuScenes data ────────────────────────────────────
echo ""
echo "[6/6] Checking for nuScenes data..."
DATA_DIR="$PROJECT/data/raw/v1.0-mini"
if [ -d "$DATA_DIR" ]; then
    echo "✅ nuScenes data already present"
else
    echo "⚠️  nuScenes data not found at $DATA_DIR"
    echo "   Transfer it from your Mac with:"
    echo "   rsync -av --progress ~/Downloads/MastersThesis/d1551/data/ \\"
    echo "     d1551@access.iss.uni-stuttgart.de:/no_backups/d1551/d1551/data/"
fi

echo ""
echo "============================================================"
echo "✅ Setup complete!"
echo ""
echo "To start training Phase 4:"
echo "  cd $PROJECT"
echo "  source env/bin/activate"
echo "  python src/training/train_phase4_gpu.py"
echo "============================================================"
