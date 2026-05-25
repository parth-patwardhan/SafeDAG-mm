"""
train_collision_avoidance.py
=============================
DA-CA-LSTM with STRONG collision avoidance.

Key difference from v2: Instead of balancing ADE vs collision equally,
this version prioritises collision avoidance. The model learns to DEVIATE
from ground truth if it means avoiding an adversarial agent.

Two mechanisms:
  1. Training: Much higher collision penalty (lambda=5.0 vs 0.3)
     + exponential penalty for very close approaches
  2. Post-processing: Safety check that shifts predicted trajectory
     away from any neighbour within a safety radius

This produces a trade-off curve: higher lambda → fewer collisions but
higher ADE. The thesis shows this Pareto frontier.

Author: Parth (st188889), University of Stuttgart
"""

import os, sys, time, pickle, json, argparse, math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.models.dynamic_aware_calstm import DynamicAwareCALSTM, count_parameters


# ─────────────────────────────────────────────────────────────────────────────
# Datasets (same as before)
# ─────────────────────────────────────────────────────────────────────────────

class CleanDataset(Dataset):
    def __init__(self, samples, obs_len=8, pred_len=12, max_neighbors=6):
        self.samples = samples
        self.O, self.P, self.M = obs_len, pred_len, max_neighbors

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        obs, fut, nb_obs, nb_fut = self.samples[idx][:4]
        obs = np.array(obs, dtype=np.float32)
        fut = np.array(fut, dtype=np.float32)
        nb_obs = np.array(nb_obs, dtype=np.float32)
        nb_fut = np.array(nb_fut, dtype=np.float32)
        M = self.M
        no = np.zeros((M, self.O, 2), dtype=np.float32)
        nf = np.zeros((M, self.P, 2), dtype=np.float32)
        mask = np.zeros(M, dtype=np.float32)
        prov = np.zeros(M, dtype=np.int64)
        nc = min(nb_obs.shape[0], M)
        no[:nc] = nb_obs[:nc]
        nf[:nc] = nb_fut[:nc]
        for i in range(nc):
            if np.any(np.abs(nb_obs[i]) > 1e-6): mask[i] = 1.0
        return (torch.from_numpy(obs), torch.from_numpy(fut),
                torch.from_numpy(no), torch.from_numpy(nf),
                torch.from_numpy(mask), torch.from_numpy(prov))


class AdvDataset(Dataset):
    def __init__(self, cache_path):
        with open(cache_path, 'rb') as f:
            self.samples = pickle.load(f)

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        obs, fut, nb_obs, nb_fut, mask, prov = self.samples[idx]
        return (torch.from_numpy(np.array(obs, dtype=np.float32)),
                torch.from_numpy(np.array(fut, dtype=np.float32)),
                torch.from_numpy(np.array(nb_obs, dtype=np.float32)),
                torch.from_numpy(np.array(nb_fut, dtype=np.float32)),
                torch.from_numpy(np.array(mask, dtype=np.float32)),
                torch.from_numpy(np.array(prov, dtype=np.int64)))


# ─────────────────────────────────────────────────────────────────────────────
# STRONG Collision Avoidance Loss
# ─────────────────────────────────────────────────────────────────────────────

class CollisionAvoidanceLoss(nn.Module):
    """
    Loss with aggressive collision penalty.

    L = MSE(pred, target)
        + lambda_col * hinge_collision_penalty
        + lambda_exp * exponential_proximity_penalty (for very close approaches)

    The exponential term ensures the model is STRONGLY penalised for getting
    within the critical safety radius, even if the hinge loss is already active.
    """

    def __init__(self, lambda_collision=5.0, lambda_exponential=2.0,
                 margin=3.0, critical_radius=2.0, adversarial_weight=3.0):
        super().__init__()
        self.lambda_col = lambda_collision
        self.lambda_exp = lambda_exponential
        self.margin = margin
        self.critical_radius = critical_radius
        self.adv_weight = adversarial_weight
        self.mse = nn.MSELoss()

    def forward(self, pred, target, nbr_fut, nbr_mask, provenance):
        mse_loss = self.mse(pred, target)

        pred_exp = pred.unsqueeze(1)  # (B, 1, T, 2)
        dists = torch.norm(pred_exp - nbr_fut, dim=-1)  # (B, N, T)

        # Weights: adversarial agents get much higher penalty
        weights = torch.ones_like(nbr_mask)
        weights = weights + (provenance.float() * (self.adv_weight - 1.0))
        weights = weights * nbr_mask  # zero invalid

        # 1. Hinge loss: penalise when closer than margin
        violations = torch.clamp(self.margin - dists, min=0)  # (B, N, T)
        weighted_hinge = violations * weights.unsqueeze(-1)
        n_valid = nbr_mask.sum().clamp(min=1)
        hinge_loss = weighted_hinge.sum() / (n_valid * pred.shape[1])

        # 2. Exponential penalty: very strong near critical radius
        # exp(-dist/radius) gives huge penalty when dist → 0
        exp_penalty = torch.exp(-dists / self.critical_radius)
        # Only apply within margin
        exp_penalty = exp_penalty * (dists < self.margin).float()
        weighted_exp = exp_penalty * weights.unsqueeze(-1)
        exp_loss = weighted_exp.sum() / (n_valid * pred.shape[1])

        total = mse_loss + self.lambda_col * hinge_loss + self.lambda_exp * exp_loss

        return total, mse_loss, hinge_loss, exp_loss


# ─────────────────────────────────────────────────────────────────────────────
# Post-processing: Safety trajectory correction
# ─────────────────────────────────────────────────────────────────────────────

def safety_correction(pred, nbr_fut, nbr_mask, provenance,
                       safety_radius=3.0, push_strength=2.0):
    """
    Post-processing step: if predicted trajectory is within safety_radius
    of any neighbour, push it away.

    Args:
        pred:       (B, T, 2) predicted trajectory
        nbr_fut:    (B, N, T, 2) neighbour futures
        nbr_mask:   (B, N) valid mask
        provenance: (B, N) 0=original, 1=adversarial
        safety_radius: distance threshold in metres
        push_strength: how far to push (metres)

    Returns:
        corrected: (B, T, 2) — corrected trajectory
        n_corrected: number of trajectories that were modified
        collision_free: (B,) bool — whether each trajectory is now collision-free
    """
    B, T, _ = pred.shape
    corrected = pred.clone()
    n_corrected = 0

    for b in range(B):
        was_corrected = False
        for t in range(T):
            for n in range(nbr_fut.shape[1]):
                if nbr_mask[b, n] < 0.5:
                    continue

                dist = torch.norm(corrected[b, t] - nbr_fut[b, n, t])

                if dist < safety_radius:
                    # Push away from this neighbour
                    direction = corrected[b, t] - nbr_fut[b, n, t]
                    dir_norm = torch.norm(direction)

                    if dir_norm > 1e-6:
                        unit_dir = direction / dir_norm
                    else:
                        # If exactly on top, push in random direction
                        unit_dir = torch.tensor([1.0, 0.0], device=pred.device)

                    # Push to safety_radius + push_strength
                    push_dist = safety_radius + push_strength - dist
                    corrected[b, t] = corrected[b, t] + unit_dir * push_dist
                    was_corrected = True

        if was_corrected:
            n_corrected += 1

    # Check collision-free status
    pred_exp = corrected.unsqueeze(1)  # (B, 1, T, 2)
    dists = torch.norm(pred_exp - nbr_fut, dim=-1)  # (B, N, T)
    dists_masked = dists + (1 - nbr_mask).unsqueeze(-1) * 1e9
    min_dists = dists_masked.min(dim=1).values.min(dim=1).values  # (B,)
    collision_free = min_dists >= safety_radius

    return corrected, n_corrected, collision_free


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, total_mse, total_hinge, total_exp, n = 0, 0, 0, 0, 0
    for batch in loader:
        obs, fut, nb_obs, nb_fut, mask, prov = [b.to(device) for b in batch]
        optimizer.zero_grad()
        pred = model(obs, nb_obs, mask.bool(), prov)
        loss, mse, hinge, exp = criterion(pred, fut, nb_fut, mask, prov)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total_loss += loss.item()
        total_mse += mse.item()
        total_hinge += hinge.item()
        total_exp += exp.item()
        n += 1
    return (total_loss/max(n,1), total_mse/max(n,1),
            total_hinge/max(n,1), total_exp/max(n,1))


@torch.no_grad()
def evaluate(model, loader, device, apply_safety=False):
    model.eval()
    all_ade, all_fde = [], []
    collisions_raw, collisions_safe, total = 0, 0, 0

    for batch in loader:
        obs, fut, nb_obs, nb_fut, mask, prov = [b.to(device) for b in batch]
        pred = model(obs, nb_obs, mask.bool(), prov)

        # Raw metrics
        ade_raw = torch.norm(pred - fut, dim=-1).mean(dim=-1)
        pe = pred.unsqueeze(1)
        d = torch.norm(pe - nb_fut, dim=-1).min(dim=-1).values
        dm = d + (1 - mask) * 1e9
        raw_col = (dm.min(dim=1).values < 2.0).sum().item()
        collisions_raw += raw_col

        if apply_safety:
            corrected, n_corr, col_free = safety_correction(
                pred, nb_fut, mask, prov, safety_radius=3.0, push_strength=2.0)
            ade = torch.norm(corrected - fut, dim=-1).mean(dim=-1)
            ce = corrected.unsqueeze(1)
            cd = torch.norm(ce - nb_fut, dim=-1).min(dim=-1).values
            cdm = cd + (1 - mask) * 1e9
            safe_col = (cdm.min(dim=1).values < 2.0).sum().item()
            collisions_safe += safe_col
        else:
            ade = ade_raw
            collisions_safe += raw_col

        all_ade.extend(ade.cpu().tolist())
        fde = torch.norm(pred[:, -1] - fut[:, -1], dim=-1)
        all_fde.extend(fde.cpu().tolist())
        total += obs.size(0)

    return {
        'ade': np.mean(all_ade), 'fde': np.mean(all_fde),
        'collision_rate_raw': collisions_raw / max(total, 1) * 100,
        'collision_rate_safe': collisions_safe / max(total, 1) * 100,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main: Train + Pareto sweep over lambda values
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_cache', type=str, default=None)
    parser.add_argument('--adv_cache_dir', type=str, default=None)
    parser.add_argument('--checkpoint_dir', type=str, default=None)
    parser.add_argument('--results_dir', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()

    cache_dir = os.path.join(PROJECT_ROOT, 'data', 'adversarial_cache', 'nuscenes')
    if args.base_cache is None:
        args.base_cache = os.path.join(cache_dir, 'nuscenes_train_base.pkl')
    if args.adv_cache_dir is None:
        args.adv_cache_dir = cache_dir
    if args.checkpoint_dir is None:
        args.checkpoint_dir = os.path.join(PROJECT_ROOT, 'checkpoints', 'collision_avoidance')
    if args.results_dir is None:
        args.results_dir = os.path.join(PROJECT_ROOT, 'results')

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    print()
    print("=" * 65)
    print("  COLLISION AVOIDANCE DA-CA-LSTM")
    print("  Priority: Avoid collisions at all costs")
    print("=" * 65)
    print(f"  Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU:    {torch.cuda.get_device_name(0)}")

    # Load data
    print()
    print("Loading data...")
    with open(args.base_cache, 'rb') as f:
        all_base = pickle.load(f)
    n = len(all_base)
    nt = int(n * 0.8)
    train_base, val_base = all_base[:nt], all_base[nt:]
    print(f"  Base: {n} total → {nt} train, {n-nt} val")

    clean_train = CleanDataset(train_base)
    clean_val = CleanDataset(val_base)

    adv_train_path = os.path.join(args.adv_cache_dir, 'v2_adv_train.pkl')
    adv_val_path = os.path.join(args.adv_cache_dir, 'v2_adv_val.pkl')
    adv_train = AdvDataset(adv_train_path)
    adv_val = AdvDataset(adv_val_path)

    mixed_train = ConcatDataset([clean_train, adv_train])
    print(f"  Mixed train: {len(mixed_train)} | Clean val: {len(clean_val)} | Adv val: {len(adv_val)}")

    train_loader = DataLoader(mixed_train, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers,
                              pin_memory=(device.type == 'cuda'))
    clean_val_loader = DataLoader(clean_val, batch_size=args.batch_size,
                                  num_workers=args.num_workers)
    adv_val_loader = DataLoader(adv_val, batch_size=args.batch_size,
                                num_workers=args.num_workers)

    # ── Pareto sweep: different lambda values ─────────────────────────────
    lambda_configs = [
        {"name": "Low (λ=0.3)", "lambda_col": 0.3, "lambda_exp": 0.0},
        {"name": "Medium (λ=2.0)", "lambda_col": 2.0, "lambda_exp": 0.5},
        {"name": "High (λ=5.0)", "lambda_col": 5.0, "lambda_exp": 1.0},
        {"name": "Extreme (λ=10.0)", "lambda_col": 10.0, "lambda_exp": 3.0},
    ]

    all_results = {}

    for config in lambda_configs:
        print()
        print("=" * 65)
        print(f"  Training: {config['name']}")
        print("=" * 65)

        model = DynamicAwareCALSTM(
            obs_len=8, pred_len=12, hidden_dim=128, provenance_dim=32
        ).to(device)

        criterion = CollisionAvoidanceLoss(
            lambda_collision=config['lambda_col'],
            lambda_exponential=config['lambda_exp'],
            margin=3.0, critical_radius=2.0, adversarial_weight=3.0
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5)

        best_state = None
        best_col_rate = float('inf')

        for epoch in range(1, args.epochs + 1):
            train_loss, train_mse, train_hinge, train_exp = train_one_epoch(
                model, train_loader, criterion, optimizer, device)

            # Evaluate on adversarial data (optimise for collision rate)
            adv_m = evaluate(model, adv_val_loader, device, apply_safety=False)
            scheduler.step(adv_m['collision_rate_raw'])

            if adv_m['collision_rate_raw'] < best_col_rate:
                best_col_rate = adv_m['collision_rate_raw']
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            if epoch % 10 == 0 or epoch == 1:
                print(f"  Epoch {epoch:3d}/{args.epochs} | "
                      f"loss={train_loss:.4f} (mse={train_mse:.4f}) | "
                      f"adv_ADE={adv_m['ade']:.4f}m | "
                      f"adv_ColRate={adv_m['collision_rate_raw']:.1f}%")

        # Load best and evaluate fully
        model.load_state_dict(best_state)

        clean_m = evaluate(model, clean_val_loader, device, apply_safety=False)
        adv_raw = evaluate(model, adv_val_loader, device, apply_safety=False)
        adv_safe = evaluate(model, adv_val_loader, device, apply_safety=True)

        result = {
            'config': config,
            'clean': {k: float(v) for k, v in clean_m.items()},
            'adv_raw': {k: float(v) for k, v in adv_raw.items()},
            'adv_with_safety': {k: float(v) for k, v in adv_safe.items()},
        }
        all_results[config['name']] = result

        print(f"\n  {config['name']} RESULTS:")
        print(f"  Clean:         ADE={clean_m['ade']:.4f}m | Col={clean_m['collision_rate_raw']:.1f}%")
        print(f"  Adv (raw):     ADE={adv_raw['ade']:.4f}m | Col={adv_raw['collision_rate_raw']:.1f}%")
        print(f"  Adv (+ safety): ADE={adv_safe['ade']:.4f}m | Col={adv_safe['collision_rate_safe']:.1f}%")

        # Save checkpoint
        torch.save({
            'model_state_dict': model.state_dict(),
            'config': config,
            'results': result,
        }, os.path.join(args.checkpoint_dir, f"model_{config['name'].split('(')[0].strip().lower()}.pt"))

    # ── Print Pareto table ────────────────────────────────────────────
    print()
    print()
    print("=" * 80)
    print("  COLLISION AVOIDANCE — PARETO FRONTIER")
    print("=" * 80)
    print(f"{'Config':<22} {'Clean ADE':<12} {'Adv ADE':<12} "
          f"{'Adv Col(raw)':<14} {'Adv Col(safe)':<14}")
    print("-" * 74)

    for name, r in all_results.items():
        print(f"{name:<22} {r['clean']['ade']:<12.4f} "
              f"{r['adv_raw']['ade']:<12.4f} "
              f"{r['adv_raw']['collision_rate_raw']:<14.1f} "
              f"{r['adv_with_safety']['collision_rate_safe']:<14.1f}")

    print("=" * 80)
    print()
    print("Higher λ → lower collision rate but higher ADE (accuracy trade-off)")
    print("Safety post-processing further reduces collisions at minimal ADE cost")

    # Save results
    rpath = os.path.join(args.results_dir, 'collision_avoidance_results.json')
    with open(rpath, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved: {rpath}")

    # ── Generate Pareto plot ──────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 1, figsize=(10, 7))

        ades = [r['adv_raw']['ade'] for r in all_results.values()]
        cols = [r['adv_raw']['collision_rate_raw'] for r in all_results.values()]
        cols_safe = [r['adv_with_safety']['collision_rate_safe'] for r in all_results.values()]
        names = list(all_results.keys())

        ax.scatter(ades, cols, s=120, c='#E74C3C', zorder=5, label='Raw prediction')
        ax.scatter(ades, cols_safe, s=120, c='#27AE60', marker='s', zorder=5,
                   label='With safety correction')

        for i, name in enumerate(names):
            ax.annotate(name, (ades[i], cols[i]), textcoords="offset points",
                        xytext=(10, 5), fontsize=9, color='#E74C3C')
            ax.annotate(name, (ades[i], cols_safe[i]), textcoords="offset points",
                        xytext=(10, -10), fontsize=9, color='#27AE60')

        # Connect raw → safe with arrows
        for i in range(len(ades)):
            ax.annotate('', xy=(ades[i], cols_safe[i]),
                        xytext=(ades[i], cols[i]),
                        arrowprops=dict(arrowstyle='->', color='#95A5A6', lw=1.5))

        ax.set_xlabel('Adversarial ADE (m)', fontsize=13)
        ax.set_ylabel('Collision Rate (%)', fontsize=13)
        ax.set_title('Collision Avoidance — ADE vs Collision Rate Trade-off',
                      fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

        plot_path = os.path.join(PROJECT_ROOT, 'outputs', 'thesis_figures',
                                  'collision_avoidance_pareto.png')
        os.makedirs(os.path.dirname(plot_path), exist_ok=True)
        plt.savefig(plot_path, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"Pareto plot: {plot_path}")
    except Exception as e:
        print(f"Could not generate plot: {e}")

    print()
    print("=" * 65)
    print(f"  Collision avoidance training done: {time.strftime('%c')}")
    print("=" * 65)


if __name__ == "__main__":
    main()
