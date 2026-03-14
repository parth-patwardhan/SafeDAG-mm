"""
run_ablation_and_plots.py
=========================
Three-in-one final experiments script:
  1. Ablation study: DA-CA-LSTM WITH provenance vs WITHOUT provenance
  2. Adversarial insertion visualization (before/after scenes)
  3. Training curves for all models

Produces thesis-ready figures saved to outputs/thesis_figures/

Author: Parth (st188889), University of Stuttgart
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
from torch.utils.data import Dataset, DataLoader, ConcatDataset

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.models.dynamic_aware_calstm import DynamicAwareCALSTM, count_parameters


# ─────────────────────────────────────────────────────────────────────────────
# Datasets (same as train_challenger_v2.py)
# ─────────────────────────────────────────────────────────────────────────────

class CleanDataset(Dataset):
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

        M = self.max_neighbors
        new_nb_obs = np.zeros((M, self.obs_len, 2), dtype=np.float32)
        new_nb_fut = np.zeros((M, self.pred_len, 2), dtype=np.float32)
        mask = np.zeros(M, dtype=np.float32)
        prov = np.zeros(M, dtype=np.int64)

        n_copy = min(nb_obs.shape[0], M)
        new_nb_obs[:n_copy] = nb_obs[:n_copy]
        new_nb_fut[:n_copy] = nb_fut[:n_copy]
        for i in range(n_copy):
            if np.any(np.abs(nb_obs[i]) > 1e-6):
                mask[i] = 1.0

        return (torch.from_numpy(obs), torch.from_numpy(fut),
                torch.from_numpy(new_nb_obs), torch.from_numpy(new_nb_fut),
                torch.from_numpy(mask), torch.from_numpy(prov))


class AdvDatasetFromCache(Dataset):
    def __init__(self, cache_path):
        with open(cache_path, 'rb') as f:
            self.samples = pickle.load(f)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        obs, fut, nb_obs, nb_fut, mask, prov = self.samples[idx]
        return (torch.from_numpy(np.array(obs, dtype=np.float32)),
                torch.from_numpy(np.array(fut, dtype=np.float32)),
                torch.from_numpy(np.array(nb_obs, dtype=np.float32)),
                torch.from_numpy(np.array(nb_fut, dtype=np.float32)),
                torch.from_numpy(np.array(mask, dtype=np.float32)),
                torch.from_numpy(np.array(prov, dtype=np.int64)))


# ─────────────────────────────────────────────────────────────────────────────
# Loss (same as v2)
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
        return mse_loss + self.lambda_collision * collision_loss, mse_loss, collision_loss


# ─────────────────────────────────────────────────────────────────────────────
# Training helpers
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device, use_prov=True):
    model.train()
    total_loss, n = 0, 0
    for batch in loader:
        obs, fut, nb_obs, nb_fut, mask, prov = [b.to(device) for b in batch]
        optimizer.zero_grad()
        if use_prov:
            pred = model(obs, nb_obs, mask.bool(), prov)
        else:
            pred = model(obs, nb_obs, mask.bool(), provenance=None)
        loss, _, _ = criterion(pred, fut, nb_fut, mask, prov)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total_loss += loss.item()
        n += 1
    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, device, use_prov=True):
    model.eval()
    all_ade, all_fde = [], []
    collisions, total = 0, 0
    for batch in loader:
        obs, fut, nb_obs, nb_fut, mask, prov = [b.to(device) for b in batch]
        if use_prov:
            pred = model(obs, nb_obs, mask.bool(), prov)
        else:
            pred = model(obs, nb_obs, mask.bool(), provenance=None)
        ade = torch.norm(pred - fut, dim=-1).mean(dim=-1)
        all_ade.extend(ade.cpu().tolist())
        fde = torch.norm(pred[:, -1] - fut[:, -1], dim=-1)
        all_fde.extend(fde.cpu().tolist())
        pred_exp = pred.unsqueeze(1)
        dists = torch.norm(pred_exp - nb_fut, dim=-1)
        min_d = dists.min(dim=-1).values
        min_d_m = min_d + (1 - mask) * 1e9
        closest = min_d_m.min(dim=1).values
        collisions += (closest < 2.0).sum().item()
        total += obs.size(0)
    return {
        'ade': np.mean(all_ade), 'fde': np.mean(all_fde),
        'collision_rate': collisions / max(total, 1) * 100,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 1. ABLATION STUDY
# ─────────────────────────────────────────────────────────────────────────────

def run_ablation(train_loader, clean_val_loader, adv_val_loader, device,
                 args, fig_dir):
    print()
    print("=" * 65)
    print("  ABLATION STUDY: Provenance Embedding Effect")
    print("=" * 65)

    results = {}

    for use_prov, label in [(False, "DA-CA-LSTM (no provenance)"),
                             (True, "DA-CA-LSTM (with provenance)")]:
        print(f"\n  Training: {label}...")

        model = DynamicAwareCALSTM(
            obs_len=args.obs_len, pred_len=args.pred_len,
            hidden_dim=args.hidden_dim, provenance_dim=32,
        ).to(device)

        criterion = ChallengerLoss(lambda_collision=0.3).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5)

        history = []
        best_combined = float('inf')
        best_state = None

        for epoch in range(1, args.ablation_epochs + 1):
            train_loss = train_one_epoch(model, train_loader, criterion,
                                          optimizer, device, use_prov=use_prov)
            clean_m = evaluate(model, clean_val_loader, device, use_prov=use_prov)
            adv_m = evaluate(model, adv_val_loader, device, use_prov=use_prov)
            combined = (clean_m['ade'] + adv_m['ade']) / 2.0
            scheduler.step(combined)

            history.append({
                'epoch': epoch, 'train_loss': train_loss,
                'clean_ade': clean_m['ade'], 'adv_ade': adv_m['ade'],
                'clean_col': clean_m['collision_rate'],
                'adv_col': adv_m['collision_rate'],
            })

            if combined < best_combined:
                best_combined = combined
                best_state = {k: v.cpu().clone()
                              for k, v in model.state_dict().items()}

            if epoch % 10 == 0 or epoch == 1:
                print(f"    Epoch {epoch:3d}/{args.ablation_epochs} | "
                      f"clean={clean_m['ade']:.4f}m | adv={adv_m['ade']:.4f}m | "
                      f"col_clean={clean_m['collision_rate']:.1f}% | "
                      f"col_adv={adv_m['collision_rate']:.1f}%")

        model.load_state_dict(best_state)
        final_clean = evaluate(model, clean_val_loader, device, use_prov=use_prov)
        final_adv = evaluate(model, adv_val_loader, device, use_prov=use_prov)

        key = 'with_prov' if use_prov else 'no_prov'
        results[key] = {
            'label': label,
            'clean': final_clean,
            'adv': final_adv,
            'history': history,
            'ade_degradation': ((final_adv['ade'] - final_clean['ade'])
                                / max(final_clean['ade'], 0.001) * 100),
            'col_degradation': (final_adv['collision_rate']
                                - final_clean['collision_rate']),
        }

        print(f"  {label} FINAL:")
        print(f"    Clean: ADE={final_clean['ade']:.4f}m | "
              f"ColRate={final_clean['collision_rate']:.1f}%")
        print(f"    Adv:   ADE={final_adv['ade']:.4f}m | "
              f"ColRate={final_adv['collision_rate']:.1f}%")

    # ── Ablation comparison table ─────────────────────────────────────────
    print()
    print("=" * 65)
    print("  ABLATION RESULTS: Impact of Provenance Embedding")
    print("=" * 65)
    print(f"{'Variant':<35} {'Clean ADE':<12} {'Adv ADE':<12} "
          f"{'Δ ADE%':<10} {'Δ ColRate':<10}")
    print("-" * 79)
    for key in ['no_prov', 'with_prov']:
        r = results[key]
        print(f"{r['label']:<35} {r['clean']['ade']:<12.4f} "
              f"{r['adv']['ade']:<12.4f} "
              f"{r['ade_degradation']:+<10.1f} "
              f"{r['col_degradation']:+<10.1f}")
    print("=" * 65)

    # ── Plot ablation: training curves comparison ─────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for key, color, ls in [('no_prov', '#e74c3c', '--'),
                            ('with_prov', '#2ecc71', '-')]:
        h = results[key]['history']
        epochs = [x['epoch'] for x in h]
        clean_ade = [x['clean_ade'] for x in h]
        adv_ade = [x['adv_ade'] for x in h]

        axes[0].plot(epochs, clean_ade, color=color, linestyle=ls,
                     label=results[key]['label'], linewidth=2)
        axes[1].plot(epochs, adv_ade, color=color, linestyle=ls,
                     label=results[key]['label'], linewidth=2)

    axes[0].set_title('Clean Scenario ADE', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('ADE (m)')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title('Adversarial Scenario ADE', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('ADE (m)')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(fig_dir, 'ablation_provenance.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# 2. ADVERSARIAL INSERTION VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────

def plot_adversarial_insertions(base_samples, adv_samples, fig_dir, n_plots=4):
    print()
    print("=" * 65)
    print("  VISUALIZATION: Adversarial Agent Insertion (Before/After)")
    print("=" * 65)

    fig, axes = plt.subplots(n_plots, 2, figsize=(14, 4 * n_plots))

    for i in range(n_plots):
        idx = i * (len(base_samples) // n_plots)

        # ── Clean scene (left) ────────────────────────────────────────────
        base = base_samples[idx]
        obs, fut, nb_obs, nb_fut = base[:4]
        obs = np.array(obs)
        fut = np.array(fut)
        nb_obs = np.array(nb_obs)
        nb_fut = np.array(nb_fut)

        ax = axes[i, 0]
        ax.plot(obs[:, 0], obs[:, 1], 'b-o', markersize=3, label='Ego obs',
                linewidth=2)
        ax.plot(fut[:, 0], fut[:, 1], 'b--o', markersize=3, alpha=0.5,
                label='Ego future')

        for j in range(nb_obs.shape[0]):
            if np.any(np.abs(nb_obs[j]) > 1e-6):
                ax.plot(nb_obs[j, :, 0], nb_obs[j, :, 1], 'g-s',
                        markersize=2, alpha=0.6)
                ax.plot(nb_fut[j, :, 0], nb_fut[j, :, 1], 'g--s',
                        markersize=2, alpha=0.3)

        ax.set_title(f'Scene {idx+1} — Original', fontsize=12,
                     fontweight='bold')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

        # ── Adversarial scene (right) ─────────────────────────────────────
        adv = adv_samples[idx]
        a_obs, a_fut, a_nb_obs, a_nb_fut, a_mask, a_prov = adv

        a_obs = np.array(a_obs)
        a_fut = np.array(a_fut)
        a_nb_obs = np.array(a_nb_obs)
        a_nb_fut = np.array(a_nb_fut)
        a_mask = np.array(a_mask)
        a_prov = np.array(a_prov)

        ax = axes[i, 1]
        ax.plot(a_obs[:, 0], a_obs[:, 1], 'b-o', markersize=3, label='Ego obs',
                linewidth=2)
        ax.plot(a_fut[:, 0], a_fut[:, 1], 'b--o', markersize=3, alpha=0.5,
                label='Ego future')

        for j in range(a_nb_obs.shape[0]):
            if a_mask[j] > 0.5:
                if a_prov[j] == 1:  # Adversarial
                    ax.plot(a_nb_obs[j, :, 0], a_nb_obs[j, :, 1], 'r-^',
                            markersize=4, linewidth=2, label='Adversarial' if j == a_nb_obs.shape[0]-1 else '')
                    ax.plot(a_nb_fut[j, :, 0], a_nb_fut[j, :, 1], 'r--^',
                            markersize=4, alpha=0.5, linewidth=2)
                else:  # Original
                    ax.plot(a_nb_obs[j, :, 0], a_nb_obs[j, :, 1], 'g-s',
                            markersize=2, alpha=0.6)
                    ax.plot(a_nb_fut[j, :, 0], a_nb_fut[j, :, 1], 'g--s',
                            markersize=2, alpha=0.3)

        ax.set_title(f'Scene {idx+1} — With Adversarial Agent', fontsize=12,
                     fontweight='bold', color='#c0392b')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

    # Add legend to first row
    blue_line = mpatches.Patch(color='blue', label='Ego vehicle')
    green_line = mpatches.Patch(color='green', label='Original neighbors')
    red_line = mpatches.Patch(color='red', label='Adversarial agent')
    axes[0, 1].legend(handles=[blue_line, green_line, red_line],
                       loc='upper right', fontsize=9)

    plt.tight_layout()
    path = os.path.join(fig_dir, 'adversarial_insertion_examples.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. TRAINING CURVES
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(fig_dir):
    print()
    print("=" * 65)
    print("  TRAINING CURVES")
    print("=" * 65)

    # Load v2 results if available
    v2_results_path = os.path.join(PROJECT_ROOT, 'checkpoints', 'nuscenes',
                                    'challenger_v2_results.json')
    if not os.path.exists(v2_results_path):
        print("  ⚠️ No v2 training history found, skipping training curves")
        return

    with open(v2_results_path) as f:
        v2_data = json.load(f)

    history = v2_data.get('history', [])
    if not history:
        print("  ⚠️ No history in results, skipping")
        return

    epochs = [h['epoch'] for h in history]
    clean_ade = [h['clean_ade'] for h in history]
    adv_ade = [h['adv_ade'] for h in history]
    clean_col = [h['clean_col'] for h in history]
    adv_col = [h['adv_col'] for h in history]
    train_loss = [h['train_loss'] for h in history]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # ADE curves
    axes[0, 0].plot(epochs, clean_ade, 'b-', linewidth=2, label='Clean')
    axes[0, 0].plot(epochs, adv_ade, 'r-', linewidth=2, label='Adversarial')
    axes[0, 0].set_title('ADE Over Training', fontsize=13, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('ADE (m)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Collision rate curves
    axes[0, 1].plot(epochs, clean_col, 'b-', linewidth=2, label='Clean')
    axes[0, 1].plot(epochs, adv_col, 'r-', linewidth=2, label='Adversarial')
    axes[0, 1].set_title('Collision Rate Over Training', fontsize=13,
                          fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Collision Rate (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Training loss
    axes[1, 0].plot(epochs, train_loss, 'k-', linewidth=2)
    axes[1, 0].set_title('Training Loss', fontsize=13, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].grid(True, alpha=0.3)

    # Combined ADE
    combined = [(c + a) / 2.0 for c, a in zip(clean_ade, adv_ade)]
    axes[1, 1].plot(epochs, combined, 'purple', linewidth=2)
    axes[1, 1].set_title('Combined ADE (Clean + Adv) / 2', fontsize=13,
                          fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('ADE (m)')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(fig_dir, 'training_curves_dacalstm.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. FINAL COMPARISON BAR CHART
# ─────────────────────────────────────────────────────────────────────────────

def plot_final_comparison(eval_results_path, fig_dir):
    print()
    print("=" * 65)
    print("  FINAL COMPARISON BAR CHART")
    print("=" * 65)

    if not os.path.exists(eval_results_path):
        print("  ⚠️ No evaluation results found, skipping bar chart")
        return

    with open(eval_results_path) as f:
        data = json.load(f)

    models = ['Baseline LSTM', 'CA-LSTM', 'DA-CA-LSTM (ours)']
    clean_ade = []
    adv_ade = []
    clean_col = []
    adv_col = []

    for m in models:
        c = data.get(f"{m}_clean", {})
        a = data.get(f"{m}_adv", {})
        clean_ade.append(c.get('ade', 0))
        adv_ade.append(a.get('ade', 0))
        clean_col.append(c.get('collision_rate', 0))
        adv_col.append(a.get('collision_rate', 0))

    x = np.arange(len(models))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ADE comparison
    bars1 = axes[0].bar(x - width/2, clean_ade, width, label='Clean',
                         color='#3498db', alpha=0.85)
    bars2 = axes[0].bar(x + width/2, adv_ade, width, label='Adversarial',
                         color='#e74c3c', alpha=0.85)
    axes[0].set_title('Average Displacement Error (ADE)', fontsize=14,
                       fontweight='bold')
    axes[0].set_ylabel('ADE (m)')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, fontsize=10)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')

    # Add value labels
    for bar in bars1:
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.05,
                     f'{bar.get_height():.2f}', ha='center', fontsize=9)
    for bar in bars2:
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.05,
                     f'{bar.get_height():.2f}', ha='center', fontsize=9)

    # Collision rate comparison
    bars3 = axes[1].bar(x - width/2, clean_col, width, label='Clean',
                         color='#3498db', alpha=0.85)
    bars4 = axes[1].bar(x + width/2, adv_col, width, label='Adversarial',
                         color='#e74c3c', alpha=0.85)
    axes[1].set_title('Collision Rate', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Collision Rate (%)')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, fontsize=10)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')

    for bar in bars3:
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                     f'{bar.get_height():.1f}%', ha='center', fontsize=9)
    for bar in bars4:
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                     f'{bar.get_height():.1f}%', ha='center', fontsize=9)

    plt.tight_layout()
    path = os.path.join(fig_dir, 'model_comparison_bars.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_cache', type=str, default=None)
    parser.add_argument('--adv_val_cache', type=str, default=None)
    parser.add_argument('--eval_results', type=str, default=None)
    parser.add_argument('--fig_dir', type=str, default=None)
    parser.add_argument('--obs_len', type=int, default=8)
    parser.add_argument('--pred_len', type=int, default=12)
    parser.add_argument('--max_neighbors', type=int, default=6)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--ablation_epochs', type=int, default=50)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()

    cache_dir = os.path.join(PROJECT_ROOT, 'data', 'adversarial_cache', 'nuscenes')
    if args.base_cache is None:
        args.base_cache = os.path.join(cache_dir, 'nuscenes_train_base.pkl')
    if args.adv_val_cache is None:
        args.adv_val_cache = os.path.join(cache_dir, 'v2_adv_val.pkl')
    if args.eval_results is None:
        args.eval_results = os.path.join(PROJECT_ROOT, 'results',
                                          'evaluation_results.json')
    if args.fig_dir is None:
        args.fig_dir = os.path.join(PROJECT_ROOT, 'outputs', 'thesis_figures')

    os.makedirs(args.fig_dir, exist_ok=True)

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    print()
    print("=" * 65)
    print("  ABLATION, VISUALIZATION & PLOTS")
    print("=" * 65)
    print(f"  Device: {device}")

    # Load data
    with open(args.base_cache, 'rb') as f:
        all_base = pickle.load(f)
    n_train = int(len(all_base) * 0.8)
    train_base = all_base[:n_train]
    val_base = all_base[n_train:]

    clean_train = CleanDataset(train_base, args.obs_len, args.pred_len,
                               args.max_neighbors)
    clean_val = CleanDataset(val_base, args.obs_len, args.pred_len,
                             args.max_neighbors)

    adv_val = AdvDatasetFromCache(args.adv_val_cache)

    # For ablation: use mixed training
    adv_train_cache = os.path.join(cache_dir, 'v2_adv_train.pkl')
    adv_train = AdvDatasetFromCache(adv_train_cache)
    mixed_train = ConcatDataset([clean_train, adv_train])

    train_loader = DataLoader(mixed_train, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers,
                              pin_memory=(device.type == 'cuda'))
    clean_val_loader = DataLoader(clean_val, batch_size=args.batch_size,
                                  shuffle=False, num_workers=args.num_workers)
    adv_val_loader = DataLoader(adv_val, batch_size=args.batch_size,
                                shuffle=False, num_workers=args.num_workers)

    # 1. Ablation study
    ablation_results = run_ablation(train_loader, clean_val_loader,
                                     adv_val_loader, device, args, args.fig_dir)

    # Save ablation results
    abl_path = os.path.join(PROJECT_ROOT, 'results', 'ablation_results.json')
    os.makedirs(os.path.dirname(abl_path), exist_ok=True)

    abl_save = {}
    for k, v in ablation_results.items():
        abl_save[k] = {
            'label': v['label'],
            'clean': {kk: float(vv) for kk, vv in v['clean'].items()},
            'adv': {kk: float(vv) for kk, vv in v['adv'].items()},
            'ade_degradation': float(v['ade_degradation']),
            'col_degradation': float(v['col_degradation']),
        }
    with open(abl_path, 'w') as f:
        json.dump(abl_save, f, indent=2)
    print(f"  Ablation results: {abl_path}")

    # 2. Visualization
    plot_adversarial_insertions(val_base, adv_val.samples, args.fig_dir)

    # 3. Training curves
    plot_training_curves(args.fig_dir)

    # 4. Comparison bar chart
    plot_final_comparison(args.eval_results, args.fig_dir)

    print()
    print("=" * 65)
    print("  ALL DONE!")
    print(f"  Figures saved to: {args.fig_dir}")
    print("=" * 65)


if __name__ == "__main__":
    main()
