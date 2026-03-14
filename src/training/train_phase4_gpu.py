"""
train_phase4_gpu.py  —  Phase 4 GPU training script
Trains Baseline LSTM -> Collision-Aware LSTM -> GAT Predictor in sequence.
"""

import os, sys, time, json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.data.nuscenes_dataset import NuScenesTrajectoryDataset
from src.models.lstm_predictor import LSTMPredictor
from src.models.collision_aware_predictor import CollisionAwarePredictor
from src.models.gat_predictor import GATPredictor
from src.training.collision_loss import CombinedTrajectoryLoss

NUSCENES_ROOT  = os.path.join(PROJECT_ROOT, 'data', 'raw', 'v1.0-mini')
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, 'experiments')
N_EPOCHS       = 100
BATCH_SIZE     = 64
LR             = 1e-3
WEIGHT_DECAY   = 1e-4
NUM_WORKERS    = 4
PRINT_EVERY    = 10

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n{'='*60}")
print(f"  Device : {device}")
if torch.cuda.is_available():
    print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print(f"  CUDA   : {torch.version.cuda}")
print(f"{'='*60}\n")

print("Loading datasets...")
train_ds = NuScenesTrajectoryDataset(NUSCENES_ROOT, version='v1.0-mini', split='train')
val_ds   = NuScenesTrajectoryDataset(NUSCENES_ROOT, version='v1.0-mini', split='val')

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())

print(f"Train: {len(train_ds):,} samples | Val: {len(val_ds):,} samples\n")


def compute_ade(pred, gt):
    return torch.norm(pred - gt, dim=-1).mean().item()

def compute_fde(pred, gt):
    return torch.norm(pred[:, -1, :] - gt[:, -1, :], dim=-1).mean().item()

def compute_collision_rate(model, loader, model_type='base', threshold=2.0):
    model.eval()
    total, collisions = 0, 0
    with torch.no_grad():
        for hist, fut, nbrs, mask in loader:
            hist = hist.to(device)
            nbrs = nbrs.to(device)
            mask = mask.to(device)
            bool_mask = mask.bool()

            pred = model(hist) if model_type == 'base' else model(hist, nbrs, bool_mask)

            nbr_last = nbrs[:, :, -1, :]
            for t in range(pred.shape[1]):
                p = pred[:, t, :].unsqueeze(1)
                d = torch.norm(p - nbr_last, dim=-1)
                d_masked = d + (1.0 - mask) * 1e6
                min_d, _ = d_masked.min(dim=1)
                has_nbr = mask.any(dim=1)
                if has_nbr.any():
                    valid = min_d[has_nbr]
                    collisions += (valid < threshold).sum().item()
                    total      += valid.numel()
    return collisions / total if total > 0 else 0.0


def train_model(model, model_name, model_type, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    criterion = nn.MSELoss() if model_type == 'base' else CombinedTrajectoryLoss(lambda_collision=0.1, margin=3.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=8)

    history  = {'train_loss': [], 'val_loss': [], 'val_ade': [], 'val_fde': []}
    best_ade = float('inf')

    print(f"\n{'='*60}")
    print(f"  Model  : {model_name}")
    print(f"  Params : {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"  Epochs : {N_EPOCHS}")
    print(f"{'='*60}")

    for epoch in range(1, N_EPOCHS + 1):
        t0 = time.time()

        model.train()
        tr_loss, n = 0.0, 0
        for hist, fut, nbrs, mask in train_loader:
            hist = hist.to(device); fut  = fut.to(device)
            nbrs = nbrs.to(device); mask = mask.to(device)
            bool_mask = mask.bool()

            optimizer.zero_grad()
            if model_type == 'base':
                pred = model(hist)
                loss = criterion(pred, fut)
            else:
                pred = model(hist, nbrs, bool_mask)
                loss, _, _ = criterion(pred, fut, nbrs, mask)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item(); n += 1
        tr_loss /= n

        model.eval()
        vl_loss, vl_ade, vl_fde, n = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for hist, fut, nbrs, mask in val_loader:
                hist = hist.to(device); fut  = fut.to(device)
                nbrs = nbrs.to(device); mask = mask.to(device)
                bool_mask = mask.bool()

                if model_type == 'base':
                    pred     = model(hist)
                    vl_loss += criterion(pred, fut).item()
                else:
                    pred = model(hist, nbrs, bool_mask)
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
            torch.save({'epoch': epoch, 'val_ade': vl_ade,
                        'model_state_dict': model.state_dict()},
                       os.path.join(save_dir, 'checkpoint_best.pt'))
            print(f"    Saved best checkpoint (epoch {epoch}, ADE={vl_ade:.4f}m)")

        if epoch % PRINT_EVERY == 0:
            print(f"Epoch {epoch:3d}/{N_EPOCHS} | train={tr_loss:.4f} | "
                  f"val={vl_loss:.4f} | ADE={vl_ade:.4f}m | "
                  f"FDE={vl_fde:.4f}m | {time.time()-t0:.1f}s")

    with open(os.path.join(save_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\n  {model_name} done. Best ADE: {best_ade:.4f}m")
    return best_ade


results = {}

baseline = LSTMPredictor(obs_len=4, pred_len=6, hidden_dim=128, num_layers=2).to(device)
best_ade = train_model(baseline, 'Baseline LSTM', 'base',
                       os.path.join(CHECKPOINT_DIR, 'gpu_baseline_lstm'))
col_rate = compute_collision_rate(baseline, val_loader, model_type='base')
results['Baseline LSTM'] = {'ade': best_ade, 'col_rate': col_rate}

ca_model = CollisionAwarePredictor(obs_len=4, pred_len=6, hidden_dim=128, num_layers=2).to(device)
best_ade = train_model(ca_model, 'Collision-Aware LSTM', 'social',
                       os.path.join(CHECKPOINT_DIR, 'gpu_collision_aware'))
col_rate = compute_collision_rate(ca_model, val_loader, model_type='social')
results['Collision-Aware LSTM'] = {'ade': best_ade, 'col_rate': col_rate}

gat_model = GATPredictor(obs_len=4, pred_len=6, hidden_dim=128, n_heads=4, num_layers=2).to(device)
best_ade = train_model(gat_model, 'GAT Predictor', 'gat',
                       os.path.join(CHECKPOINT_DIR, 'gpu_gat'))
col_rate = compute_collision_rate(gat_model, val_loader, model_type='gat')
results['GAT Predictor'] = {'ade': best_ade, 'col_rate': col_rate}

print(f"\n{'='*60}")
print(f"  FINAL RESULTS — GPU Training ({N_EPOCHS} epochs)")
print(f"{'='*60}")
print(f"{'Model':28s} {'Best ADE':>10s} {'Collision Rate':>16s}")
print(f"{'-'*60}")
for name, r in results.items():
    print(f"{name:28s} {r['ade']:>9.4f}m {r['col_rate']:>15.2%}")
print(f"{'='*60}\n")

with open(os.path.join(PROJECT_ROOT, 'experiments', 'gpu_results.json'), 'w') as f:
    json.dump(results, f, indent=2)
print("Results saved to experiments/gpu_results.json")
