"""
train_phase4_gpu.py
-------------------
Phase 4 training script — runs on the university GPU server.

Trains all three models in sequence and produces a final comparison table:
    1. Baseline LSTM         (re-run for fair comparison on same hardware)
    2. Collision-Aware LSTM  (Phase 3 model)
    3. GAT Predictor         (Phase 4 model — the new contribution)

Designed for Slurm GPU nodes. Auto-detects CUDA. Uses num_workers=4
(safe on Linux, unlike Mac where it must be 0).

Run on the server:
    salloc -t 4:00:00 --gpus=1 --mem=20G --qos=interactive
    module load cuda
    source env/bin/activate
    python src/training/train_phase4_gpu.py

Author : Parth (st188889), University of Stuttgart
Thesis : Collision-Aware Trajectory Prediction for Modified Driving Scenarios
"""

import os
import sys
import time
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# ── Make sure src/ is importable ──────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.data.nuscenes_dataset import NuScenesTrajectoryDataset
from src.models.lstm_predictor import LSTMPredictor
from src.models.collision_aware_predictor import CollisionAwarePredictor
from src.models.gat_predictor import GATPredictor
from src.training.collision_loss import CombinedTrajectoryLoss

# ══════════════════════════════════════════════════════════════════════════
# Config
# ══════════════════════════════════════════════════════════════════════════

NUSCENES_ROOT  = os.path.join(PROJECT_ROOT, 'data', 'raw', 'v1.0-mini')
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, 'experiments')
N_EPOCHS       = 100       # more epochs on GPU — fast enough
BATCH_SIZE     = 64        # larger batch on GPU
LR             = 1e-3
WEIGHT_DECAY   = 1e-4
NUM_WORKERS    = 4         # safe on Linux GPU server
PRINT_EVERY    = 10

# ══════════════════════════════════════════════════════════════════════════
# Device
# ══════════════════════════════════════════════════════════════════════════

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n{'='*60}")
print(f"  Device  : {device}")
if torch.cuda.is_available():
    print(f"  GPU     : {torch.cuda.get_device_name(0)}")
    print(f"  CUDA    : {torch.version.cuda}")
print(f"{'='*60}\n")

# ══════════════════════════════════════════════════════════════════════════
# Data
# ══════════════════════════════════════════════════════════════════════════

print("Loading datasets...")
train_ds = NuScenesTrajectoryDataset(
    nusc_root=NUSCENES_ROOT, version='v1.0-mini',
    obs_len=4, pred_len=6, split='train', verbose=True,
)
val_ds = NuScenesTrajectoryDataset(
    nusc_root=NUSCENES_ROOT, version='v1.0-mini',
    obs_len=4, pred_len=6, split='val', verbose=False,
)

train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available()
)
val_loader = DataLoader(
    val_ds, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available()
)

print(f"Train: {len(train_ds):,} samples | Val: {len(val_ds):,} samples\n")

# ══════════════════════════════════════════════════════════════════════════
# Metrics
# ══════════════════════════════════════════════════════════════════════════

def compute_ade(pred, gt):
    return torch.norm(pred - gt, dim=-1).mean().item()

def compute_fde(pred, gt):
    return torch.norm(pred[:, -1, :] - gt[:, -1, :], dim=-1).mean().item()

def compute_collision_rate(model, loader, threshold=2.0, model_type='base'):
    model.eval()
    total, collisions = 0, 0
    with torch.no_grad():
        for batch in loader:
            hist = batch['target_hist'].to(device)
            nbrs = batch['neighbor_hists'].to(device)
            mask = batch['neighbor_mask'].to(device)

            if model_type == 'base':
                pred = model(hist)
            else:
                pred = model(hist, nbrs, mask)

            nbr_last  = nbrs[:, :, -1, :]
            pred_exp  = pred.unsqueeze(1)
            nbr_exp   = nbr_last.unsqueeze(2)
            dists     = torch.norm(pred_exp - nbr_exp, dim=-1)

            large = 1e6 * (~mask).float().unsqueeze(-1)
            dists_m   = dists * mask.float().unsqueeze(-1) + large
            min_dists = dists_m.min(dim=1).values

            has_nbr = mask.any(dim=-1)
            if has_nbr.any():
                valid = min_dists[has_nbr]
                collisions += (valid < threshold).sum().item()
                total      += valid.numel()

    return collisions / total if total > 0 else 0.0

# ══════════════════════════════════════════════════════════════════════════
# Generic training function
# ══════════════════════════════════════════════════════════════════════════

def train_model(model, model_name, model_type, n_epochs, save_dir):
    """
    model_type : 'base' | 'social' | 'gat'
        'base'   — LSTMPredictor (no neighbours)
        'social' — CollisionAwarePredictor (LSTM + collision loss)
        'gat'    — GATPredictor (GAT + collision loss)
    """
    os.makedirs(save_dir, exist_ok=True)

    if model_type == 'base':
        criterion = nn.MSELoss()
    else:
        criterion = CombinedTrajectoryLoss(lambda_collision=0.1, margin=3.0)

    optimiser = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode='min', factor=0.5, patience=8, verbose=False
    )

    history = {'train_loss': [], 'val_loss': [], 'val_ade': [], 'val_fde': []}
    best_ade = float('inf')

    print(f"\n{'='*60}")
    print(f"  Model  : {model_name}")
    print(f"  Params : {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"  Epochs : {n_epochs}")
    print(f"{'='*60}")

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()

        # ── Train ──
        model.train()
        tr_loss, n = 0.0, 0
        for batch in train_loader:
            hist = batch['target_hist'].to(device)
            fut  = batch['target_fut'].to(device)
            nbrs = batch['neighbor_hists'].to(device)
            mask = batch['neighbor_mask'].to(device)

            optimiser.zero_grad()

            if model_type == 'base':
                pred = model(hist)
                loss = criterion(pred, fut)
            else:
                pred = model(hist, nbrs, mask)
                loss, _, _ = criterion(pred, fut, nbrs, mask)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            tr_loss += loss.item(); n += 1
        tr_loss /= n

        # ── Validate ──
        model.eval()
        vl_loss, vl_ade, vl_fde, n = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                hist = batch['target_hist'].to(device)
                fut  = batch['target_fut'].to(device)
                nbrs = batch['neighbor_hists'].to(device)
                mask = batch['neighbor_mask'].to(device)

                if model_type == 'base':
                    pred     = model(hist)
                    vl_loss += criterion(pred, fut).item()
                else:
                    pred = model(hist, nbrs, mask)
                    l, _, _ = criterion(pred, fut, nbrs, mask)
                    vl_loss += l.item()

                vl_ade += compute_ade(pred, fut)
                vl_fde += compute_fde(pred, fut)
                n += 1
        vl_loss /= n; vl_ade /= n; vl_fde /= n

        scheduler.step(vl_loss)
        history['train_loss'].append(tr_loss)
        history['val_loss'].append(vl_loss)
        history['val_ade'].append(vl_ade)
        history['val_fde'].append(vl_fde)

        if vl_ade < best_ade:
            best_ade = vl_ade
            torch.save({
                'epoch': epoch, 'val_ade': vl_ade,
                'model_state_dict': model.state_dict(),
            }, os.path.join(save_dir, 'checkpoint_best.pt'))
            print(f"    💾 Best saved (ADE: {vl_ade:.4f}m)")

        if epoch % PRINT_EVERY == 0:
            print(
                f"Epoch {epoch:3d}/{n_epochs} | "
                f"train: {tr_loss:.4f} | "
                f"val: {vl_loss:.4f} | "
                f"ADE: {vl_ade:.4f}m | "
                f"FDE: {vl_fde:.4f}m | "
                f"{time.time()-t0:.1f}s"
            )

    with open(os.path.join(save_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\n✅ {model_name} done. Best ADE: {best_ade:.4f}m")
    return history, best_ade

# ══════════════════════════════════════════════════════════════════════════
# Main — train all three models
# ══════════════════════════════════════════════════════════════════════════

results = {}

# ── 1. Baseline LSTM ──────────────────────────────────────────────────────
baseline = LSTMPredictor(obs_len=4, pred_len=6, hidden_dim=128, num_layers=2).to(device)
_, best_ade = train_model(
    baseline, 'Baseline LSTM', 'base', N_EPOCHS,
    os.path.join(CHECKPOINT_DIR, 'gpu_baseline_lstm')
)
col_rate = compute_collision_rate(baseline, val_loader, model_type='base')
results['Baseline LSTM'] = {'ade': best_ade, 'col_rate': col_rate}

# ── 2. Collision-Aware LSTM ───────────────────────────────────────────────
ca_model = CollisionAwarePredictor(
    obs_len=4, pred_len=6, hidden_dim=128, num_layers=2
).to(device)
_, best_ade = train_model(
    ca_model, 'Collision-Aware LSTM', 'social', N_EPOCHS,
    os.path.join(CHECKPOINT_DIR, 'gpu_collision_aware')
)
col_rate = compute_collision_rate(ca_model, val_loader, model_type='social')
results['Collision-Aware LSTM'] = {'ade': best_ade, 'col_rate': col_rate}

# ── 3. GAT Predictor ──────────────────────────────────────────────────────
gat_model = GATPredictor(
    obs_len=4, pred_len=6, hidden_dim=128, n_heads=4, num_layers=2
).to(device)
_, best_ade = train_model(
    gat_model, 'GAT Predictor', 'gat', N_EPOCHS,
    os.path.join(CHECKPOINT_DIR, 'gpu_gat')
)
col_rate = compute_collision_rate(gat_model, val_loader, model_type='gat')
results['GAT Predictor'] = {'ade': best_ade, 'col_rate': col_rate}

# ══════════════════════════════════════════════════════════════════════════
# Final comparison table
# ══════════════════════════════════════════════════════════════════════════

print(f"\n{'='*60}")
print(f"  FINAL RESULTS — GPU Training ({N_EPOCHS} epochs)")
print(f"{'='*60}")
print(f"{'Model':28s} {'Best ADE':>10s} {'Collision Rate':>16s}")
print(f"{'-'*60}")
for name, r in results.items():
    print(f"{name:28s} {r['ade']:>9.4f}m {r['col_rate']:>15.2%}")
print(f"{'='*60}\n")

# Save results
with open(os.path.join(PROJECT_ROOT, 'experiments', 'gpu_results.json'), 'w') as f:
    json.dump(results, f, indent=2)
print("Results saved to experiments/gpu_results.json")
