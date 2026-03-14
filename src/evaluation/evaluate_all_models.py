"""
evaluate_all_models.py
======================
Comprehensive evaluation: trains baseline models on the same data as DA-CA-LSTM,
then evaluates ALL models on both clean and adversarial validation sets.

This produces the main comparison table for the thesis.

The baseline checkpoints from experiments/ were trained on nuScenes-mini with
obs_len=4, pred_len=6 — different dimensions from the full pipeline (obs=8, pred=12).
So this script re-trains lightweight baselines on the same data for fair comparison.

Run on cluster:
    sbatch jobs/04_evaluate_all.sh

Author: Parth (st188889), University of Stuttgart
Thesis: Collision-Aware Trajectory Prediction for Modified Driving Scenarios
"""

import os
import sys
import time
import pickle
import json
import argparse
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ── Project root ──────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.models.dynamic_aware_calstm import DynamicAwareCALSTM, count_parameters


# ─────────────────────────────────────────────────────────────────────────────
# Baseline Models (self-contained, no external dependencies)
# ─────────────────────────────────────────────────────────────────────────────

class BaselineLSTM(nn.Module):
    """Simple seq2seq LSTM — no social context, no collision awareness."""

    def __init__(self, obs_len=8, pred_len=12, input_dim=2, hidden_dim=128,
                 num_layers=2, dropout=0.1):
        super().__init__()
        self.pred_len = pred_len
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.encoder = nn.LSTM(input_dim, hidden_dim, num_layers,
                               batch_first=True,
                               dropout=dropout if num_layers > 1 else 0.0)
        self.decoder = nn.LSTM(input_dim, hidden_dim, num_layers,
                               batch_first=True,
                               dropout=dropout if num_layers > 1 else 0.0)
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, input_dim),
        )

    def _to_disp(self, pos):
        zeros = torch.zeros(*pos.shape[:-2], 1, pos.shape[-1],
                            device=pos.device, dtype=pos.dtype)
        padded = torch.cat([zeros, pos], dim=-2)
        return padded[..., 1:, :] - padded[..., :-1, :]

    def forward(self, hist, **kwargs):
        # Ignores neighbors — baseline has no social context
        disp = self._to_disp(hist)
        _, (h, c) = self.encoder(disp)

        inp = torch.zeros(hist.size(0), 1, self.input_dim,
                          device=hist.device, dtype=hist.dtype)
        hidden = (h, c)
        preds = []
        for _ in range(self.pred_len):
            out, hidden = self.decoder(inp, hidden)
            step = self.output_head(out.squeeze(1))
            preds.append(step)
            inp = step.unsqueeze(1)
        return torch.stack(preds, dim=1)


class CollisionAwareLSTM(nn.Module):
    """CA-LSTM with social pooling but NO provenance embedding."""

    def __init__(self, obs_len=8, pred_len=12, input_dim=2, hidden_dim=128,
                 num_layers=2, dropout=0.1, pooling='max'):
        super().__init__()
        self.pred_len = pred_len
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.pooling = pooling

        self.target_encoder = nn.LSTM(input_dim, hidden_dim, num_layers,
                                      batch_first=True,
                                      dropout=dropout if num_layers > 1 else 0.0)
        self.neighbour_encoder = nn.LSTM(input_dim, hidden_dim, num_layers,
                                         batch_first=True,
                                         dropout=dropout if num_layers > 1 else 0.0)
        self.fusion_h = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.fusion_c = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.decoder = nn.LSTM(input_dim, hidden_dim, num_layers,
                               batch_first=True,
                               dropout=dropout if num_layers > 1 else 0.0)
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
            nn.Linear(hidden_dim // 2, input_dim),
        )

    def _to_disp(self, pos):
        zeros = torch.zeros(*pos.shape[:-2], 1, pos.shape[-1],
                            device=pos.device, dtype=pos.dtype)
        padded = torch.cat([zeros, pos], dim=-2)
        return padded[..., 1:, :] - padded[..., :-1, :]

    def forward(self, hist, nbr_hists=None, nbr_mask=None, **kwargs):
        disp = self._to_disp(hist)
        _, (h_t, c_t) = self.target_encoder(disp)

        B = hist.size(0)

        if nbr_hists is not None and nbr_mask is not None:
            _, max_nbr, seq_len, feat = nbr_hists.shape
            nbr_disp = self._to_disp(nbr_hists)
            nbr_flat = nbr_disp.reshape(B * max_nbr, seq_len, feat)
            _, (h_nbr, _) = self.neighbour_encoder(nbr_flat)
            nbr_enc = h_nbr[-1].reshape(B, max_nbr, self.hidden_dim)

            mask_exp = nbr_mask.unsqueeze(-1).float()
            if self.pooling == 'max':
                nbr_enc = nbr_enc * mask_exp + (1 - mask_exp) * (-1e9)
                social, _ = nbr_enc.max(dim=1)
            else:
                nbr_enc = nbr_enc * mask_exp
                counts = mask_exp.sum(dim=1).clamp(min=1)
                social = nbr_enc.sum(dim=1) / counts
        else:
            social = torch.zeros(B, self.hidden_dim, device=hist.device)

        fused_h = self.fusion_h(torch.cat([h_t[-1], social], dim=-1))
        fused_c = self.fusion_c(torch.cat([c_t[-1], social], dim=-1))

        h_init = h_t.clone()
        c_init = c_t.clone()
        h_init[-1] = fused_h
        c_init[-1] = fused_c

        inp = torch.zeros(B, 1, self.input_dim, device=hist.device, dtype=hist.dtype)
        hidden = (h_init, c_init)
        preds = []
        for _ in range(self.pred_len):
            out, hidden = self.decoder(inp, hidden)
            step = self.output_head(out.squeeze(1))
            preds.append(step)
            inp = step.unsqueeze(1)
        return torch.stack(preds, dim=1)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset wrappers
# ─────────────────────────────────────────────────────────────────────────────

class CleanDataset(Dataset):
    """Base samples without adversarial insertion — for clean evaluation."""

    def __init__(self, samples, obs_len=8, pred_len=12, max_neighbors=6):
        self.samples = samples
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.max_neighbors = max_neighbors

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        obs, fut, nb_obs, nb_fut = sample[:4]

        obs = np.array(obs, dtype=np.float32)
        fut = np.array(fut, dtype=np.float32)
        nb_obs = np.array(nb_obs, dtype=np.float32)
        nb_fut = np.array(nb_fut, dtype=np.float32)

        # Build mask and provenance for clean data
        n_orig = nb_obs.shape[0]
        new_nb_obs = np.zeros((self.max_neighbors, self.obs_len, 2), dtype=np.float32)
        new_nb_fut = np.zeros((self.max_neighbors, self.pred_len, 2), dtype=np.float32)
        mask = np.zeros(self.max_neighbors, dtype=np.float32)
        prov = np.zeros(self.max_neighbors, dtype=np.int64)

        n_copy = min(n_orig, self.max_neighbors)
        new_nb_obs[:n_copy] = nb_obs[:n_copy]
        new_nb_fut[:n_copy] = nb_fut[:n_copy]

        for i in range(n_copy):
            if np.any(np.abs(nb_obs[i]) > 1e-6):
                mask[i] = 1.0

        return (
            torch.from_numpy(obs),
            torch.from_numpy(fut),
            torch.from_numpy(new_nb_obs),
            torch.from_numpy(new_nb_fut),
            torch.from_numpy(mask),
            torch.from_numpy(prov),
        )


class AdvDatasetFromCache(Dataset):
    """Load adversarial samples from pickle cache."""

    def __init__(self, cache_path):
        with open(cache_path, 'rb') as f:
            self.samples = pickle.load(f)
        print(f"  Loaded {len(self.samples)} adversarial samples from {cache_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        obs, fut, nb_obs, nb_fut, mask, prov = sample
        return (
            torch.from_numpy(np.array(obs, dtype=np.float32)),
            torch.from_numpy(np.array(fut, dtype=np.float32)),
            torch.from_numpy(np.array(nb_obs, dtype=np.float32)),
            torch.from_numpy(np.array(nb_fut, dtype=np.float32)),
            torch.from_numpy(np.array(mask, dtype=np.float32)),
            torch.from_numpy(np.array(prov, dtype=np.int64)),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Training helper (for retraining baselines)
# ─────────────────────────────────────────────────────────────────────────────

def train_model(model, train_loader, val_loader, device, epochs=50,
                lr=1e-3, model_name="Model", use_neighbors=False,
                use_provenance=False):
    """Quick training loop for baseline models."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5,
    )
    mse_loss = nn.MSELoss()

    best_ade = float('inf')
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            obs, fut, nb_obs, nb_fut, mask, prov = [b.to(device) for b in batch]
            optimizer.zero_grad()

            if use_provenance:
                pred = model(obs, nb_obs, mask.bool(), prov)
            elif use_neighbors:
                pred = model(obs, nb_obs, mask.bool())
            else:
                pred = model(obs)

            loss = mse_loss(pred, fut)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        # Validation
        model.eval()
        all_ade = []
        with torch.no_grad():
            for batch in val_loader:
                obs, fut, nb_obs, nb_fut, mask, prov = [b.to(device) for b in batch]

                if use_provenance:
                    pred = model(obs, nb_obs, mask.bool(), prov)
                elif use_neighbors:
                    pred = model(obs, nb_obs, mask.bool())
                else:
                    pred = model(obs)

                ade = torch.norm(pred - fut, dim=-1).mean(dim=-1)
                all_ade.extend(ade.cpu().tolist())

        avg_ade = np.mean(all_ade)
        scheduler.step(avg_ade)

        if avg_ade < best_ade:
            best_ade = avg_ade
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            print(f"  {model_name} epoch {epoch:3d}/{epochs} | "
                  f"ADE={avg_ade:.4f}m | best={best_ade:.4f}m")

    model.load_state_dict(best_state)
    print(f"  {model_name} trained. Best ADE: {best_ade:.4f}m")
    return best_ade


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation function
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_model(model, loader, device, use_neighbors=False,
                   use_provenance=False, collision_margin=2.0):
    """Evaluate a model on a dataset. Returns dict of metrics."""
    model.eval()
    all_ade = []
    all_fde = []
    total_collisions = 0
    total_samples = 0

    for batch in loader:
        obs, fut, nb_obs, nb_fut, mask, prov = [b.to(device) for b in batch]

        if use_provenance:
            pred = model(obs, nb_obs, mask.bool(), prov)
        elif use_neighbors:
            pred = model(obs, nb_obs, mask.bool())
        else:
            pred = model(obs)

        # ADE
        ade = torch.norm(pred - fut, dim=-1).mean(dim=-1)
        all_ade.extend(ade.cpu().tolist())

        # FDE
        fde = torch.norm(pred[:, -1] - fut[:, -1], dim=-1)
        all_fde.extend(fde.cpu().tolist())

        # Collision rate
        pred_exp = pred.unsqueeze(1)  # (B, 1, T, 2)
        dists = torch.norm(pred_exp - nb_fut, dim=-1)  # (B, N, T)
        min_per_nbr = dists.min(dim=-1).values  # (B, N)
        min_per_nbr_masked = min_per_nbr + (1 - mask) * 1e9
        closest = min_per_nbr_masked.min(dim=1).values  # (B,)
        collisions = (closest < collision_margin).sum().item()
        total_collisions += collisions
        total_samples += obs.size(0)

    return {
        'ade': np.mean(all_ade),
        'fde': np.mean(all_fde),
        'collision_rate': total_collisions / max(total_samples, 1) * 100,
        'n_samples': total_samples,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Evaluate all models')
    parser.add_argument('--base_cache', type=str, default=None)
    parser.add_argument('--adv_val_cache', type=str, default=None)
    parser.add_argument('--challenger_checkpoint', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--obs_len', type=int, default=8)
    parser.add_argument('--pred_len', type=int, default=12)
    parser.add_argument('--max_neighbors', type=int, default=6)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--baseline_epochs', type=int, default=50)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()

    # Resolve paths
    cache_dir = os.path.join(PROJECT_ROOT, 'data', 'adversarial_cache', 'nuscenes')

    if args.base_cache is None:
        args.base_cache = os.path.join(cache_dir, 'nuscenes_train_base.pkl')
    if args.adv_val_cache is None:
        args.adv_val_cache = os.path.join(cache_dir,
                                           'nuscenes_train_adversarial_val.pkl')
    if args.challenger_checkpoint is None:
        args.challenger_checkpoint = os.path.join(
            PROJECT_ROOT, 'checkpoints', 'nuscenes', 'best_challenger.pt')
    if args.output_dir is None:
        args.output_dir = os.path.join(PROJECT_ROOT, 'results')

    os.makedirs(args.output_dir, exist_ok=True)

    # Device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    print()
    print("=" * 70)
    print("  COMPREHENSIVE MODEL EVALUATION")
    print("  Thesis: Collision-Aware Trajectory Prediction")
    print("=" * 70)
    print(f"  Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU:    {torch.cuda.get_device_name(0)}")
    print("=" * 70)

    # ── Load data ─────────────────────────────────────────────────────────
    print()
    print("Loading datasets...")

    with open(args.base_cache, 'rb') as f:
        all_base = pickle.load(f)

    n_total = len(all_base)
    n_train = int(n_total * 0.8)
    train_base = all_base[:n_train]
    val_base = all_base[n_train:]
    print(f"  Base samples: {n_total} total, {len(train_base)} train, "
          f"{len(val_base)} val")

    # Clean datasets
    clean_train = CleanDataset(train_base, args.obs_len, args.pred_len,
                               args.max_neighbors)
    clean_val = CleanDataset(val_base, args.obs_len, args.pred_len,
                             args.max_neighbors)

    # Adversarial val dataset
    if os.path.exists(args.adv_val_cache):
        adv_val = AdvDatasetFromCache(args.adv_val_cache)
    else:
        print(f"  ⚠️  Adversarial val cache not found: {args.adv_val_cache}")
        print("  Will only evaluate on clean data.")
        adv_val = None

    # DataLoaders
    train_loader = DataLoader(clean_train, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers,
                              pin_memory=(device.type == 'cuda'))
    clean_val_loader = DataLoader(clean_val, batch_size=args.batch_size,
                                  shuffle=False, num_workers=args.num_workers,
                                  pin_memory=(device.type == 'cuda'))

    adv_val_loader = None
    if adv_val is not None:
        adv_val_loader = DataLoader(adv_val, batch_size=args.batch_size,
                                    shuffle=False, num_workers=args.num_workers,
                                    pin_memory=(device.type == 'cuda'))

    # ── Train baselines on the same data ──────────────────────────────────
    print()
    print("=" * 70)
    print("  Phase 1: Training baseline models (for fair comparison)")
    print("=" * 70)

    # 1. Baseline LSTM
    print()
    print("Training Baseline LSTM...")
    baseline_lstm = BaselineLSTM(
        obs_len=args.obs_len, pred_len=args.pred_len,
        hidden_dim=args.hidden_dim,
    ).to(device)
    train_model(baseline_lstm, train_loader, clean_val_loader, device,
                epochs=args.baseline_epochs, model_name="Baseline LSTM",
                use_neighbors=False)

    # 2. Collision-Aware LSTM
    print()
    print("Training CA-LSTM...")
    ca_lstm = CollisionAwareLSTM(
        obs_len=args.obs_len, pred_len=args.pred_len,
        hidden_dim=args.hidden_dim,
    ).to(device)
    train_model(ca_lstm, train_loader, clean_val_loader, device,
                epochs=args.baseline_epochs, model_name="CA-LSTM",
                use_neighbors=True)

    # 3. Load DA-CA-LSTM (already trained)
    print()
    print("Loading DA-CA-LSTM (Challenger)...")
    da_calstm = DynamicAwareCALSTM(
        obs_len=args.obs_len, pred_len=args.pred_len,
        hidden_dim=args.hidden_dim, provenance_dim=32,
    ).to(device)

    ckpt = torch.load(args.challenger_checkpoint, map_location=device,
                       weights_only=False)
    da_calstm.load_state_dict(ckpt['model_state_dict'])
    print(f"  Loaded from: {args.challenger_checkpoint}")
    print(f"  Trained for {ckpt.get('epoch', '?')} epochs, "
          f"best ADE: {ckpt.get('best_ade', '?')}")

    # ── Evaluate all models ───────────────────────────────────────────────
    print()
    print("=" * 70)
    print("  Phase 2: Evaluation on clean + adversarial data")
    print("=" * 70)

    models = [
        ("Baseline LSTM", baseline_lstm, False, False),
        ("CA-LSTM", ca_lstm, True, False),
        ("DA-CA-LSTM (ours)", da_calstm, True, True),
    ]

    results = {}

    for name, model, use_nbr, use_prov in models:
        print(f"\n  Evaluating {name}...")

        # Clean data
        clean_metrics = evaluate_model(model, clean_val_loader, device,
                                       use_neighbors=use_nbr,
                                       use_provenance=use_prov)
        results[f"{name}_clean"] = clean_metrics
        print(f"    Clean:  ADE={clean_metrics['ade']:.4f}m | "
              f"FDE={clean_metrics['fde']:.4f}m | "
              f"ColRate={clean_metrics['collision_rate']:.1f}%")

        # Adversarial data
        if adv_val_loader is not None:
            adv_metrics = evaluate_model(model, adv_val_loader, device,
                                         use_neighbors=use_nbr,
                                         use_provenance=use_prov)
            results[f"{name}_adv"] = adv_metrics
            print(f"    Adv:    ADE={adv_metrics['ade']:.4f}m | "
                  f"FDE={adv_metrics['fde']:.4f}m | "
                  f"ColRate={adv_metrics['collision_rate']:.1f}%")

            # Degradation
            ade_deg = ((adv_metrics['ade'] - clean_metrics['ade'])
                       / max(clean_metrics['ade'], 0.001) * 100)
            col_deg = (adv_metrics['collision_rate']
                       - clean_metrics['collision_rate'])
            results[f"{name}_degradation"] = {
                'ade_increase_pct': ade_deg,
                'collision_rate_increase': col_deg,
            }
            print(f"    Degrad: ADE +{ade_deg:.1f}% | ColRate +{col_deg:.1f}pp")

    # ── Print final comparison table ──────────────────────────────────────
    print()
    print()
    print("=" * 70)
    print("  THESIS RESULTS — Model Comparison Table")
    print("=" * 70)
    print()
    print(f"{'Model':<22} {'Scenario':<10} {'ADE (m)':<10} {'FDE (m)':<10} "
          f"{'ColRate%':<10} {'ADE Δ%':<10}")
    print("-" * 72)

    for name, _, _, _ in models:
        # Clean row
        c = results.get(f"{name}_clean", {})
        print(f"{name:<22} {'Clean':<10} {c.get('ade',0):<10.4f} "
              f"{c.get('fde',0):<10.4f} {c.get('collision_rate',0):<10.1f} "
              f"{'—':<10}")

        # Adversarial row
        a = results.get(f"{name}_adv", {})
        d = results.get(f"{name}_degradation", {})
        if a:
            deg_str = f"+{d.get('ade_increase_pct', 0):.1f}%"
            print(f"{'':<22} {'Adv':<10} {a.get('ade',0):<10.4f} "
                  f"{a.get('fde',0):<10.4f} {a.get('collision_rate',0):<10.1f} "
                  f"{deg_str:<10}")
        print()

    print("=" * 70)
    print()

    # ── Save results ──────────────────────────────────────────────────────
    results_path = os.path.join(args.output_dir, 'evaluation_results.json')
    # Convert numpy to Python types for JSON serialization
    json_results = {}
    for k, v in results.items():
        if isinstance(v, dict):
            json_results[k] = {kk: float(vv) if isinstance(vv, (np.floating, float))
                               else vv for kk, vv in v.items()}
        else:
            json_results[k] = v

    with open(results_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"Results saved to: {results_path}")

    # ── Parameter count comparison ────────────────────────────────────────
    print()
    print("Parameter counts:")
    print(f"  Baseline LSTM:    {count_parameters(baseline_lstm):,}")
    print(f"  CA-LSTM:          {count_parameters(ca_lstm):,}")
    print(f"  DA-CA-LSTM (ours): {count_parameters(da_calstm):,}")

    print()
    print("=" * 70)
    print(f"Evaluation complete: {time.strftime('%c')}")
    print("=" * 70)


if __name__ == "__main__":
    main()
