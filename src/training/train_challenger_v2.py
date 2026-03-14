"""
train_challenger_v2.py
======================
Train DA-CA-LSTM on MIXED clean + adversarial data.

Key fix: v1 trained only on adversarial data, so the model couldn't
generalize to clean scenes. This version trains on 50% clean + 50%
adversarial data, which is the correct experimental setup because:
  - The model learns normal trajectory prediction from clean data
  - The provenance embedding learns to activate only when adversarial
    agents are present (flag=1)
  - On clean data, all provenance flags are 0, so the model behaves
    like a standard CA-LSTM

Author: Parth (st188889), University of Stuttgart
"""

import os
import sys
import time
import pickle
import argparse
import json
import math
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.models.dynamic_aware_calstm import DynamicAwareCALSTM, count_parameters


# ─────────────────────────────────────────────────────────────────────────────
# Adversarial agent generation (same as v1)
# ─────────────────────────────────────────────────────────────────────────────

def generate_adversarial_agent(ego_future, obs_len=8, pred_len=12, dt=0.5,
                                num_restarts=5, num_iters=150, lr=0.05):
    ego_fut = ego_future.detach().float()
    T = ego_fut.shape[0]
    best_result = None
    best_min_dist = float('inf')

    for restart in range(num_restarts):
        torch.manual_seed(restart * 137 + 42)
        mid = ego_fut[T // 2]
        angle_init = torch.rand(1).item() * 2 * math.pi
        dist_init = 5.0 + torch.rand(1).item() * 15.0

        start_x = nn.Parameter(torch.tensor(mid[0].item() + dist_init * math.cos(angle_init)))
        start_y = nn.Parameter(torch.tensor(mid[1].item() + dist_init * math.sin(angle_init)))
        heading = nn.Parameter(torch.tensor(angle_init + math.pi))
        speed = nn.Parameter(torch.tensor(5.0))
        optimizer = torch.optim.Adam([start_x, start_y, heading, speed], lr=lr)

        for _ in range(num_iters):
            optimizer.zero_grad()
            s = torch.clamp(speed, 1.0, 12.0)
            vx = s * torch.cos(heading)
            vy = s * torch.sin(heading)
            times = torch.arange(T, dtype=torch.float32) * dt
            xs = start_x + vx * times
            ys = start_y + vy * times
            traj = torch.stack([xs, ys], dim=1)
            dists = torch.norm(traj - ego_fut, dim=1)
            loss = -1.0 * torch.logsumexp(-dists / 1.0, dim=0)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            s = torch.clamp(speed, 1.0, 12.0)
            vx = s * torch.cos(heading)
            vy = s * torch.sin(heading)
            times_fut = torch.arange(T, dtype=torch.float32) * dt
            fut_traj = torch.stack([start_x + vx * times_fut,
                                    start_y + vy * times_fut], dim=1)
            times_obs = -torch.arange(obs_len, 0, -1, dtype=torch.float32) * dt
            obs_traj = torch.stack([start_x + vx * times_obs,
                                    start_y + vy * times_obs], dim=1)
            min_dist = torch.norm(fut_traj - ego_fut, dim=1).min().item()

        if min_dist < best_min_dist:
            best_min_dist = min_dist
            best_result = {
                'obs': obs_traj.numpy().astype(np.float32),
                'fut': fut_traj.numpy().astype(np.float32),
                'min_dist': min_dist,
            }

    return best_result


# ─────────────────────────────────────────────────────────────────────────────
# Clean dataset (provenance all zeros)
# ─────────────────────────────────────────────────────────────────────────────

class CleanDataset(Dataset):
    """Base samples with no adversarial agents. All provenance flags = 0."""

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

        n_orig = nb_obs.shape[0]
        new_nb_obs = np.zeros((self.max_neighbors, self.obs_len, 2), dtype=np.float32)
        new_nb_fut = np.zeros((self.max_neighbors, self.pred_len, 2), dtype=np.float32)
        mask = np.zeros(self.max_neighbors, dtype=np.float32)
        prov = np.zeros(self.max_neighbors, dtype=np.int64)  # ALL ZERO = clean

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


# ─────────────────────────────────────────────────────────────────────────────
# Adversarial dataset
# ─────────────────────────────────────────────────────────────────────────────

class AdversarialDataset(Dataset):
    """Samples with one adversarial agent inserted. Provenance flag = 1."""

    def __init__(self, base_samples, obs_len=8, pred_len=12,
                 max_neighbors=6, cache_path=None, verbose=True):
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.max_neighbors = max_neighbors

        if cache_path and os.path.exists(cache_path):
            if verbose:
                print(f"  Loading adversarial cache: {cache_path}")
            with open(cache_path, 'rb') as f:
                self.samples = pickle.load(f)
            if verbose:
                print(f"  ✅ {len(self.samples)} adversarial samples loaded")
            return

        if verbose:
            print(f"  Generating adversarial samples for {len(base_samples)} scenes...")

        self.samples = []
        t0 = time.time()
        for i, base in enumerate(base_samples):
            self.samples.append(self._process(base))
            if verbose and (i + 1) % 500 == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                eta = (len(base_samples) - i - 1) / max(rate, 0.001)
                print(f"    [{i+1}/{len(base_samples)}] "
                      f"{rate:.1f}/s, ETA: {eta/60:.1f} min")

        if verbose:
            print(f"  ✅ Generated {len(self.samples)} adversarial samples "
                  f"in {time.time()-t0:.0f}s")

        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, 'wb') as f:
                pickle.dump(self.samples, f)
            if verbose:
                print(f"  Saved cache to: {cache_path}")

    def _process(self, base_sample):
        obs, fut, nb_obs, nb_fut = base_sample[:4]
        obs = np.array(obs, dtype=np.float32)
        fut = np.array(fut, dtype=np.float32)
        nb_obs = np.array(nb_obs, dtype=np.float32)
        nb_fut = np.array(nb_fut, dtype=np.float32)

        orig_mask = np.any(np.abs(nb_obs) > 1e-6, axis=(1, 2))
        adv = generate_adversarial_agent(torch.from_numpy(fut).float(),
                                          obs_len=self.obs_len,
                                          pred_len=self.pred_len)

        M = self.max_neighbors
        new_nb_obs = np.zeros((M, self.obs_len, 2), dtype=np.float32)
        new_nb_fut = np.zeros((M, self.pred_len, 2), dtype=np.float32)
        new_mask = np.zeros(M, dtype=np.float32)
        new_prov = np.zeros(M, dtype=np.int64)

        n_copy = min(nb_obs.shape[0], M - 1)
        new_nb_obs[:n_copy] = nb_obs[:n_copy]
        new_nb_fut[:n_copy] = nb_fut[:n_copy]
        new_mask[:n_copy] = orig_mask[:n_copy].astype(np.float32)
        new_prov[:n_copy] = 0  # original

        # Last slot = adversarial agent
        slot = M - 1
        new_nb_obs[slot, :min(adv['obs'].shape[0], self.obs_len)] = \
            adv['obs'][:self.obs_len]
        new_nb_fut[slot, :min(adv['fut'].shape[0], self.pred_len)] = \
            adv['fut'][:self.pred_len]
        new_mask[slot] = 1.0
        new_prov[slot] = 1  # ADVERSARIAL

        return (obs, fut, new_nb_obs, new_nb_fut, new_mask, new_prov)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        obs, fut, nb_obs, nb_fut, mask, prov = self.samples[idx]
        return (
            torch.from_numpy(np.array(obs, dtype=np.float32)),
            torch.from_numpy(np.array(fut, dtype=np.float32)),
            torch.from_numpy(np.array(nb_obs, dtype=np.float32)),
            torch.from_numpy(np.array(nb_fut, dtype=np.float32)),
            torch.from_numpy(np.array(mask, dtype=np.float32)),
            torch.from_numpy(np.array(prov, dtype=np.int64)),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Loss function (same as v1)
# ─────────────────────────────────────────────────────────────────────────────

class ChallengerLoss(nn.Module):
    def __init__(self, lambda_collision=0.3, margin=3.0, adversarial_weight=2.0):
        super().__init__()
        self.lambda_collision = lambda_collision
        self.margin = margin
        self.adversarial_weight = adversarial_weight
        self.mse = nn.MSELoss()

    def forward(self, pred, target, nbr_fut, nbr_mask, provenance):
        mse_loss = self.mse(pred, target)
        if self.lambda_collision == 0:
            return mse_loss, mse_loss, torch.tensor(0.0, device=pred.device)

        pred_exp = pred.unsqueeze(1)
        dists = torch.norm(pred_exp - nbr_fut, dim=-1)
        violations = torch.clamp(self.margin - dists, min=0)

        weights = torch.ones_like(nbr_mask)
        weights = weights + (provenance.float() * (self.adversarial_weight - 1.0))
        weights = weights * nbr_mask

        weighted_violations = violations * weights.unsqueeze(-1)
        n_valid = nbr_mask.sum().clamp(min=1)
        collision_loss = weighted_violations.sum() / (n_valid * pred.shape[1])

        total = mse_loss + self.lambda_collision * collision_loss
        return total, mse_loss, collision_loss


# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, total_mse, total_col, n = 0, 0, 0, 0
    for batch in loader:
        obs, fut, nb_obs, nb_fut, mask, prov = [b.to(device) for b in batch]
        optimizer.zero_grad()
        pred = model(obs, nb_obs, mask.bool(), prov)
        loss, mse, col = criterion(pred, fut, nb_fut, mask, prov)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total_loss += loss.item()
        total_mse += mse.item()
        total_col += col.item()
        n += 1
    return total_loss/max(n,1), total_mse/max(n,1), total_col/max(n,1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, n = 0, 0
    all_ade, all_fde = [], []
    collisions, total_samples = 0, 0

    for batch in loader:
        obs, fut, nb_obs, nb_fut, mask, prov = [b.to(device) for b in batch]
        pred = model(obs, nb_obs, mask.bool(), prov)
        loss, _, _ = criterion(pred, fut, nb_fut, mask, prov)
        total_loss += loss.item()
        n += 1

        ade = torch.norm(pred - fut, dim=-1).mean(dim=-1)
        all_ade.extend(ade.cpu().tolist())
        fde = torch.norm(pred[:, -1] - fut[:, -1], dim=-1)
        all_fde.extend(fde.cpu().tolist())

        pred_exp = pred.unsqueeze(1)
        dists = torch.norm(pred_exp - nb_fut, dim=-1)
        min_dists = dists.min(dim=-1).values
        min_dists_masked = min_dists + (1 - mask) * 1e9
        closest = min_dists_masked.min(dim=1).values
        collisions += (closest < 2.0).sum().item()
        total_samples += obs.size(0)

    return {
        'loss': total_loss / max(n, 1),
        'ade': np.mean(all_ade),
        'fde': np.mean(all_fde),
        'collision_rate': collisions / max(total_samples, 1) * 100,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Train DA-CA-LSTM v2 (mixed)')
    parser.add_argument('--base_cache', type=str, default=None)
    parser.add_argument('--adv_cache_dir', type=str, default=None)
    parser.add_argument('--checkpoint_dir', type=str, default=None)
    parser.add_argument('--obs_len', type=int, default=8)
    parser.add_argument('--pred_len', type=int, default=12)
    parser.add_argument('--max_neighbors', type=int, default=6)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--provenance_dim', type=int, default=32)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--lambda_collision', type=float, default=0.3)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--print_every', type=int, default=5)
    args = parser.parse_args()

    # Resolve paths
    cache_dir = os.path.join(PROJECT_ROOT, 'data', 'adversarial_cache', 'nuscenes')
    if args.base_cache is None:
        args.base_cache = os.path.join(cache_dir, 'nuscenes_train_base.pkl')
    if args.adv_cache_dir is None:
        args.adv_cache_dir = cache_dir
    if args.checkpoint_dir is None:
        args.checkpoint_dir = os.path.join(PROJECT_ROOT, 'checkpoints', 'nuscenes')

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    print()
    print("=" * 65)
    print("  DA-CA-LSTM v2 — Mixed Clean + Adversarial Training")
    print("=" * 65)
    print(f"  Device:       {device}")
    if device.type == 'cuda':
        print(f"  GPU:          {torch.cuda.get_device_name(0)}")
    print(f"  Epochs:       {args.epochs}")
    print(f"  Batch size:   {args.batch_size}")
    print(f"  λ_collision:  {args.lambda_collision}")
    print("=" * 65)

    # ── Load base data ────────────────────────────────────────────────────
    print()
    print("Loading data...")
    with open(args.base_cache, 'rb') as f:
        all_base = pickle.load(f)

    n_total = len(all_base)
    n_train = int(n_total * 0.8)
    train_base = all_base[:n_train]
    val_base = all_base[n_train:]
    print(f"  Base: {n_total} total → {len(train_base)} train, {len(val_base)} val")

    # ── Create clean datasets ─────────────────────────────────────────────
    print()
    print("Building clean datasets...")
    clean_train = CleanDataset(train_base, args.obs_len, args.pred_len,
                               args.max_neighbors)
    clean_val = CleanDataset(val_base, args.obs_len, args.pred_len,
                             args.max_neighbors)
    print(f"  Clean train: {len(clean_train)} | Clean val: {len(clean_val)}")

    # ── Create adversarial datasets ───────────────────────────────────────
    print()
    print("Building adversarial datasets...")
    adv_train = AdversarialDataset(
        train_base, args.obs_len, args.pred_len, args.max_neighbors,
        cache_path=os.path.join(args.adv_cache_dir, 'v2_adv_train.pkl'),
        verbose=True,
    )
    adv_val = AdversarialDataset(
        val_base, args.obs_len, args.pred_len, args.max_neighbors,
        cache_path=os.path.join(args.adv_cache_dir, 'v2_adv_val.pkl'),
        verbose=True,
    )

    # ── MIXED training set: clean + adversarial ───────────────────────────
    print()
    mixed_train = ConcatDataset([clean_train, adv_train])
    mixed_val_clean = clean_val  # evaluate separately
    mixed_val_adv = adv_val

    print(f"  Mixed training set: {len(mixed_train)} samples "
          f"({len(clean_train)} clean + {len(adv_train)} adv)")

    train_loader = DataLoader(mixed_train, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers,
                              pin_memory=(device.type == 'cuda'))
    clean_val_loader = DataLoader(mixed_val_clean, batch_size=args.batch_size,
                                  shuffle=False, num_workers=args.num_workers)
    adv_val_loader = DataLoader(mixed_val_adv, batch_size=args.batch_size,
                                shuffle=False, num_workers=args.num_workers)

    # ── Model ─────────────────────────────────────────────────────────────
    model = DynamicAwareCALSTM(
        obs_len=args.obs_len, pred_len=args.pred_len, input_dim=2,
        hidden_dim=args.hidden_dim, num_layers=2, dropout=0.1,
        pooling='max', provenance_dim=args.provenance_dim,
    ).to(device)

    print()
    print(f"  Model:      DA-CA-LSTM")
    print(f"  Parameters: {count_parameters(model):,}")

    criterion = ChallengerLoss(
        lambda_collision=args.lambda_collision, margin=3.0,
        adversarial_weight=2.0,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                  weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=8,
    )

    # ── Training ──────────────────────────────────────────────────────────
    print()
    print("=" * 65)
    print("  Training on mixed clean + adversarial data")
    print("=" * 65)

    best_combined_ade = float('inf')
    best_epoch = 0
    history = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        et0 = time.time()

        train_loss, train_mse, train_col = train_one_epoch(
            model, train_loader, criterion, optimizer, device)

        clean_m = evaluate(model, clean_val_loader, criterion, device)
        adv_m = evaluate(model, adv_val_loader, criterion, device)

        # Combined metric: average of clean + adversarial ADE
        # This ensures the model balances both scenarios
        combined_ade = (clean_m['ade'] + adv_m['ade']) / 2.0

        scheduler.step(combined_ade)

        if combined_ade < best_combined_ade:
            best_combined_ade = combined_ade
            best_epoch = epoch
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_combined_ade': best_combined_ade,
                'clean_ade': clean_m['ade'],
                'adv_ade': adv_m['ade'],
                'args': vars(args),
            }, os.path.join(args.checkpoint_dir, 'best_challenger_v2.pt'))
            print(f"    Saved best (epoch {epoch}: "
                  f"clean={clean_m['ade']:.4f}m, adv={adv_m['ade']:.4f}m, "
                  f"combined={combined_ade:.4f}m)")

        if epoch % args.print_every == 0 or epoch == 1:
            lr_now = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch:3d}/{args.epochs} | "
                  f"train={train_loss:.4f} | "
                  f"clean_ADE={clean_m['ade']:.4f}m "
                  f"(col={clean_m['collision_rate']:.1f}%) | "
                  f"adv_ADE={adv_m['ade']:.4f}m "
                  f"(col={adv_m['collision_rate']:.1f}%) | "
                  f"lr={lr_now:.1e} | {time.time()-et0:.1f}s")

        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'clean_ade': clean_m['ade'],
            'clean_fde': clean_m['fde'],
            'clean_col': clean_m['collision_rate'],
            'adv_ade': adv_m['ade'],
            'adv_fde': adv_m['fde'],
            'adv_col': adv_m['collision_rate'],
            'combined_ade': combined_ade,
        })

    total_time = time.time() - t0

    # ── Load best and report ──────────────────────────────────────────────
    ckpt = torch.load(os.path.join(args.checkpoint_dir, 'best_challenger_v2.pt'),
                       map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])

    final_clean = evaluate(model, clean_val_loader, criterion, device)
    final_adv = evaluate(model, adv_val_loader, criterion, device)

    print()
    print("=" * 65)
    print(f"  Training complete: {total_time/60:.1f} minutes")
    print(f"  Best epoch: {best_epoch}")
    print("=" * 65)
    print()
    print("  FINAL DA-CA-LSTM v2 RESULTS")
    print("  " + "-" * 55)
    print(f"  Clean:  ADE={final_clean['ade']:.4f}m | "
          f"FDE={final_clean['fde']:.4f}m | "
          f"ColRate={final_clean['collision_rate']:.1f}%")
    print(f"  Adv:    ADE={final_adv['ade']:.4f}m | "
          f"FDE={final_adv['fde']:.4f}m | "
          f"ColRate={final_adv['collision_rate']:.1f}%")
    print()
    ade_deg = ((final_adv['ade'] - final_clean['ade'])
               / max(final_clean['ade'], 0.001) * 100)
    print(f"  ADE degradation (clean→adv): {ade_deg:+.1f}%")
    print("=" * 65)

    # Save results
    results = {
        'model': 'DA-CA-LSTM-v2',
        'clean': {k: float(v) for k, v in final_clean.items()},
        'adversarial': {k: float(v) for k, v in final_adv.items()},
        'ade_degradation_pct': float(ade_deg),
        'best_epoch': best_epoch,
        'total_minutes': total_time / 60,
        'n_params': count_parameters(model),
        'history': history,
    }
    results_path = os.path.join(args.checkpoint_dir, 'challenger_v2_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  Results: {results_path}")

    print()
    print("=" * 65)
    print(f"DA-CA-LSTM v2 done: {time.strftime('%c')}")
    print(f"Best model: {os.path.join(args.checkpoint_dir, 'best_challenger_v2.pt')}")
    print("Next: sbatch jobs/05_final_eval.sh")
    print("=" * 65)


if __name__ == "__main__":
    main()
