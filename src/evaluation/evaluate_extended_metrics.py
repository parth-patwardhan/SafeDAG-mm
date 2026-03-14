"""
evaluate_extended_metrics.py
-----------------------------
Computes full evaluation metrics from the thesis proposal:
    Standard:   ADE, FDE
    NEW:        Miss Rate, Collision Rate, Min Safe Distance, Avg TTC

Run from project root (venv activated, GPU node):
    python3 src/evaluation/evaluate_extended_metrics.py

Author : Parth (st188889), University of Stuttgart
Thesis : Collision-Aware Trajectory Prediction for Modified Driving Scenarios
"""

import os, sys, json, time
import torch
import numpy as np
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.data.nuscenes_dataset import NuScenesTrajectoryDataset
from src.models.lstm_predictor import LSTMPredictor
from src.models.collision_aware_predictor import CollisionAwarePredictor
from src.models.gat_predictor import GATPredictor

NUSC_ROOT        = os.path.join(PROJECT_ROOT, 'data', 'raw', 'v1.0-mini')
DEVICE           = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE       = 64
OBS_LEN          = 4
PRED_LEN         = 6
MISS_THRESH      = 2.0
COLLISION_THRESH = 2.0
TTC_CAP          = 10.0

EXPERIMENTS = {
    'Baseline LSTM': {
        'ckpt':  os.path.join(PROJECT_ROOT, 'experiments', 'gpu_baseline_lstm',   'checkpoint_best.pt'),
        'model': 'LSTMPredictor',
    },
    'Collision-Aware LSTM': {
        'ckpt':  os.path.join(PROJECT_ROOT, 'experiments', 'gpu_collision_aware', 'checkpoint_best.pt'),
        'model': 'CollisionAwarePredictor',
    },
    'GAT Predictor': {
        'ckpt':  os.path.join(PROJECT_ROOT, 'experiments', 'gpu_gat',             'checkpoint_best.pt'),
        'model': 'GATPredictor',
    },
}


def load_model(model_name, ckpt_path):
    if model_name == 'LSTMPredictor':
        model = LSTMPredictor(obs_len=OBS_LEN, pred_len=PRED_LEN)
    elif model_name == 'CollisionAwarePredictor':
        model = CollisionAwarePredictor(obs_len=OBS_LEN, pred_len=PRED_LEN)
    else:
        model = GATPredictor(obs_len=OBS_LEN, pred_len=PRED_LEN)

    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        state = ckpt['model_state_dict']
    elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
        state = ckpt['state_dict']
    else:
        state = ckpt
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    return model


def run_forward(model, model_name, hist, nbr_hists, nbr_mask):
    if model_name == 'LSTMPredictor':
        return model(hist)
    return model(hist, nbr_hists, nbr_mask)


def evaluate(model, model_name, loader):
    ade_list, fde_list, miss_list = [], [], []
    col_num, col_den = 0, 0
    msd_list, ttc_list = [], []

    with torch.no_grad():
        for batch in loader:
            hist     = batch[0].to(DEVICE)
            fut      = batch[1].to(DEVICE)
            nbr_hist = batch[2].to(DEVICE)
            nbr_mask = batch[3].to(DEVICE)

            pred  = run_forward(model, model_name, hist, nbr_hist, nbr_mask)
            B     = hist.shape[0]
            valid = nbr_mask > 0.5   # float32 mask → bool

            # ADE
            ade_list.append(torch.norm(pred - fut, dim=-1).mean().item())

            # FDE + Miss Rate
            fde_per = torch.norm(pred[:, -1, :] - fut[:, -1, :], dim=-1)
            fde_list.append(fde_per.mean().item())
            miss_list.append((fde_per > MISS_THRESH).float().mean().item())

            # Collision Rate
            nbr_last = nbr_hist[:, :, -1, :]
            for t in range(PRED_LEN):
                pt   = pred[:, t, :].unsqueeze(1)
                dist = torch.norm(pt - nbr_last, dim=-1)
                col_den += valid.sum().item()
                col_num += ((dist < COLLISION_THRESH) & valid).sum().item()

            # Min Safe Distance
            for b in range(B):
                vidx = valid[b].nonzero(as_tuple=True)[0]
                if len(vidx) == 0:
                    continue
                nbr_pos = nbr_last[b, vidx, :]
                min_d = float('inf')
                for t in range(PRED_LEN):
                    d = torch.norm(pred[b, t].unsqueeze(0) - nbr_pos, dim=-1).min().item()
                    min_d = min(min_d, d)
                msd_list.append(min_d)

            # TTC
            if nbr_hist.shape[2] >= 2:
                tgt_vel = (pred[:, 1, :] - pred[:, 0, :]) / 0.5
                nbr_vel = (nbr_hist[:, :, -1, :] - nbr_hist[:, :, -2, :]) / 0.5
                for b in range(B):
                    vidx = valid[b].nonzero(as_tuple=True)[0]
                    for j in vidx:
                        rel_pos = pred[b, 0, :] - nbr_last[b, j, :]
                        rel_vel = tgt_vel[b] - nbr_vel[b, j, :]
                        dist_v  = torch.norm(rel_pos).item()
                        nrp     = rel_pos / (torch.norm(rel_pos) + 1e-6)
                        closing = -torch.dot(nrp, rel_vel).item()
                        ttc_list.append(min(dist_v / closing, TTC_CAP) if closing > 0.1 else TTC_CAP)

    return {
        'ADE (m)':            round(float(np.mean(ade_list)), 4),
        'FDE (m)':            round(float(np.mean(fde_list)), 4),
        'Miss Rate (%)':      round(float(np.mean(miss_list)) * 100, 2),
        'Collision Rate (%)': round((col_num / col_den * 100) if col_den > 0 else 0.0, 2),
        'Min Safe Dist (m)':  round(float(np.mean(msd_list)), 4) if msd_list else float('nan'),
        'Avg TTC (s)':        round(float(np.mean(ttc_list)), 4) if ttc_list else float('nan'),
    }


def main():
    print("=" * 65)
    print("  Extended Metrics Evaluation")
    print("  Thesis: Collision-Aware Trajectory Prediction")
    print("=" * 65)
    print(f"  Device : {DEVICE}\n")

    print("  Loading validation dataset ...")
    val_ds = NuScenesTrajectoryDataset(
        data_root=NUSC_ROOT, version='v1.0-mini',
        split='val', obs_len=OBS_LEN, pred_len=PRED_LEN,
    )
    loader = DataLoader(val_ds, batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=0,
                        pin_memory=torch.cuda.is_available())
    print(f"  Val samples : {len(val_ds):,}\n")

    all_results = {}
    for name, cfg in EXPERIMENTS.items():
        print(f"{'─'*65}\n  Evaluating: {name}")
        model = load_model(cfg['model'], cfg['ckpt'])
        t0    = time.time()
        res   = evaluate(model, cfg['model'], loader)
        print(f"  Done in {time.time()-t0:.1f}s")
        for k, v in res.items():
            print(f"    {k:<25} {v}")
        all_results[name] = res

    print(f"\n{'='*65}\n  FINAL COMPARISON TABLE\n{'='*65}")
    col_w   = 22
    metrics = list(next(iter(all_results.values())).keys())
    print(f"{'Metric':<25}" + "".join(f"{n:<{col_w}}" for n in all_results))
    print("-" * (25 + col_w * len(all_results)))
    for m in metrics:
        print(f"{m:<25}" + "".join(f"{str(all_results[n][m]):<{col_w}}" for n in all_results))

    out = os.path.join(PROJECT_ROOT, 'experiments', 'extended_metrics.json')
    with open(out, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Saved → experiments/extended_metrics.json\n{'='*65}")


if __name__ == '__main__':
    main()
