"""
run_ablation_study.py
----------------------
Ablation study for the thesis — tests 6 variants:
    1. λ=0.0  (no collision penalty)
    2. λ=0.05
    3. λ=0.1  (ours)
    4. λ=0.5
    5. Mean pooling (instead of max)
    6. No social context (LSTM baseline behaviour)

Each variant trains for 50 epochs (~5 min per variant on GTX 1080 Ti).
Results saved to experiments/ablation_results.json

Run from project root (venv activated, GPU node):
    python3 src/training/run_ablation_study.py

Author : Parth (st188889), University of Stuttgart
Thesis : Collision-Aware Trajectory Prediction for Modified Driving Scenarios
"""

import os, sys, json, time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.data.nuscenes_dataset import NuScenesTrajectoryDataset
from src.models.lstm_predictor import LSTMPredictor

NUSC_ROOT        = os.path.join(PROJECT_ROOT, 'data', 'raw', 'v1.0-mini')
DEVICE           = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OBS_LEN          = 4
PRED_LEN         = 6
EPOCHS           = 50
BATCH_SIZE       = 64
LR               = 1e-3
COLLISION_MARGIN = 3.0
COLLISION_THRESH = 2.0

ABLATIONS = [
    {'name': 'lambda=0.0 (no penalty)', 'lam': 0.0,  'pooling': 'max'},
    {'name': 'lambda=0.05',             'lam': 0.05, 'pooling': 'max'},
    {'name': 'lambda=0.1 (ours)',       'lam': 0.1,  'pooling': 'max'},
    {'name': 'lambda=0.5',              'lam': 0.5,  'pooling': 'max'},
    {'name': 'mean pooling',            'lam': 0.1,  'pooling': 'mean'},
    {'name': 'no social context',       'lam': 0.0,  'pooling': 'none'},
]


# ── Ablation model — supports max/mean/none pooling ───────────────────────

class AblationModel(nn.Module):
    def __init__(self, obs_len=4, pred_len=6, hidden_dim=128,
                 num_layers=2, dropout=0.1, pooling='max'):
        super().__init__()
        self.pred_len   = pred_len
        self.hidden_dim = hidden_dim
        self.pooling    = pooling

        self.target_encoder = nn.LSTM(2, hidden_dim, num_layers,
                                      batch_first=True,
                                      dropout=dropout if num_layers > 1 else 0.0)
        if pooling != 'none':
            self.nbr_encoder = nn.LSTM(2, hidden_dim, num_layers,
                                       batch_first=True,
                                       dropout=dropout if num_layers > 1 else 0.0)
            self.fusion_h = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim))
            self.fusion_c = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim))

        self.decoder     = nn.LSTM(2, hidden_dim, num_layers,
                                   batch_first=True,
                                   dropout=dropout if num_layers > 1 else 0.0)
        self.output_head = nn.Linear(hidden_dim, 2)

    def forward(self, hist, nbr_hists=None, nbr_mask=None):
        # Displacements
        disp = torch.zeros_like(hist)
        disp[:, 1:] = hist[:, 1:] - hist[:, :-1]
        _, (h, c) = self.target_encoder(disp)

        if self.pooling != 'none' and nbr_hists is not None:
            B, max_nbr, obs_len, _ = nbr_hists.shape
            nbr_flat = nbr_hists.view(B * max_nbr, obs_len, 2)
            nd = torch.zeros_like(nbr_flat)
            nd[:, 1:] = nbr_flat[:, 1:] - nbr_flat[:, :-1]
            _, (hn, _) = self.nbr_encoder(nd)
            h_top_nbr = hn[-1].view(B, max_nbr, self.hidden_dim)

            valid = (nbr_mask > 0.5).unsqueeze(-1).float()

            if self.pooling == 'max':
                h_masked = h_top_nbr + (1 - valid) * (-1e9)
                social, _ = h_masked.max(dim=1)
            else:  # mean
                h_masked  = h_top_nbr * valid
                cnt       = valid.sum(dim=1).clamp(min=1)
                social    = h_masked.sum(dim=1) / cnt

            h_fused = self.fusion_h(torch.cat([h[-1], social], dim=-1))
            c_fused = self.fusion_c(torch.cat([c[-1], social], dim=-1))
            h = h.clone(); c = c.clone()
            h[-1] = h_fused; c[-1] = c_fused

        dec_input = hist[:, -1:, :]
        preds = []
        for _ in range(self.pred_len):
            out, (h, c) = self.decoder(dec_input, (h, c))
            step = self.output_head(out)
            preds.append(step)
            dec_input = step
        return torch.cat(preds, dim=1)


def hinge_loss(pred, nbr_hists, nbr_mask, delta=COLLISION_MARGIN):
    nbr_last = nbr_hists[:, :, -1, :]
    B, pred_len, _ = pred.shape
    loss, cnt = torch.tensor(0.0, device=pred.device), 0
    for b in range(B):
        vidx = (nbr_mask[b] > 0.5).nonzero(as_tuple=True)[0]
        if len(vidx) == 0:
            continue
        nbr_pos = nbr_last[b, vidx, :]
        for t in range(pred_len):
            dist  = torch.norm(pred[b, t].unsqueeze(0) - nbr_pos, dim=-1)
            loss += (torch.clamp(delta - dist, min=0.0) ** 2).mean()
            cnt  += 1
    return loss / cnt if cnt > 0 else loss


def train_variant(variant, train_loader, val_loader):
    name    = variant['name']
    lam     = variant['lam']
    pooling = variant['pooling']

    print(f"\n{'─'*60}")
    print(f"  Variant  : {name}")
    print(f"  lambda={lam}  pooling={pooling}")
    print(f"{'─'*60}")

    use_social = (pooling != 'none')
    if use_social:
        model = AblationModel(obs_len=OBS_LEN, pred_len=PRED_LEN,
                              pooling=pooling).to(DEVICE)
    else:
        model = LSTMPredictor(obs_len=OBS_LEN, pred_len=PRED_LEN).to(DEVICE)

    opt  = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sch  = optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)
    mse  = nn.MSELoss()
    best = float('inf')
    t0   = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            hist     = batch[0].to(DEVICE)
            fut      = batch[1].to(DEVICE)
            nbr_hist = batch[2].to(DEVICE)
            nbr_mask = batch[3].to(DEVICE)
            opt.zero_grad()
            pred = model(hist, nbr_hist, nbr_mask) if use_social else model(hist)
            loss = mse(pred, fut)
            if lam > 0 and use_social:
                loss = loss + lam * hinge_loss(pred, nbr_hist, nbr_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_losses.append(loss.item())

        model.eval()
        val_ades = []
        col_num, col_den = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                hist     = batch[0].to(DEVICE)
                fut      = batch[1].to(DEVICE)
                nbr_hist = batch[2].to(DEVICE)
                nbr_mask = batch[3].to(DEVICE)
                pred = model(hist, nbr_hist, nbr_mask) if use_social else model(hist)
                val_ades.append(torch.norm(pred - fut, dim=-1).mean().item())
                nbr_last = nbr_hist[:, :, -1, :]
                valid    = nbr_mask > 0.5
                for t in range(PRED_LEN):
                    pt   = pred[:, t, :].unsqueeze(1)
                    dist = torch.norm(pt - nbr_last, dim=-1)
                    col_den += valid.sum().item()
                    col_num += ((dist < COLLISION_THRESH) & valid).sum().item()

        val_ade = float(np.mean(val_ades))
        sch.step(val_ade)
        if val_ade < best:
            best = val_ade

        if epoch % 10 == 0:
            col_rate = (col_num / col_den * 100) if col_den > 0 else 0.0
            print(f"  Epoch {epoch:3d}/{EPOCHS} | "
                  f"train={np.mean(train_losses):.4f} | "
                  f"val_ade={val_ade:.4f}m | "
                  f"col={col_rate:.2f}% | "
                  f"{time.time()-t0:.0f}s")

    col_rate = (col_num / col_den * 100) if col_den > 0 else 0.0
    result = {
        'Best Val ADE (m)':   round(best, 4),
        'Collision Rate (%)': round(col_rate, 2),
        'Train Time (s)':     round(time.time() - t0, 1),
    }
    print(f"  RESULT → ADE={best:.4f}m  Col={col_rate:.2f}%")
    return result


def main():
    print("=" * 60)
    print("  Ablation Study")
    print("  Thesis: Collision-Aware Trajectory Prediction")
    print("=" * 60)
    print(f"  Device  : {DEVICE}")
    print(f"  Epochs  : {EPOCHS} per variant ({len(ABLATIONS)} variants)\n")

    print("  Loading datasets ...")
    train_ds = NuScenesTrajectoryDataset(
        data_root=NUSC_ROOT, version='v1.0-mini',
        split='train', obs_len=OBS_LEN, pred_len=PRED_LEN)
    val_ds = NuScenesTrajectoryDataset(
        data_root=NUSC_ROOT, version='v1.0-mini',
        split='val', obs_len=OBS_LEN, pred_len=PRED_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0)
    print(f"  Train: {len(train_ds):,}  Val: {len(val_ds):,}")

    all_results = {}
    for v in ABLATIONS:
        all_results[v['name']] = train_variant(v, train_loader, val_loader)

    print(f"\n{'='*60}")
    print("  ABLATION RESULTS")
    print(f"{'='*60}")
    print(f"{'Variant':<28} {'ADE':>8} {'Col Rate':>12} {'Time':>8}")
    print("-" * 60)
    for name, res in all_results.items():
        marker = " <-- ours" if name == 'lambda=0.1 (ours)' else ""
        print(f"{name:<28} {res['Best Val ADE (m)']:>8.4f} "
              f"{res['Collision Rate (%)']:>11.2f}% "
              f"{res['Train Time (s)']:>7.0f}s{marker}")

    out = os.path.join(PROJECT_ROOT, 'experiments', 'ablation_results.json')
    with open(out, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Saved → experiments/ablation_results.json\n{'='*60}")


if __name__ == '__main__':
    main()
