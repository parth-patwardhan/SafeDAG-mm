"""
train_dynamic_aware_model.py
=============================
Dynamic-Aware Collision-Avoiding LSTM (DA-CA-LSTM)

This is the CORE NOVEL CONTRIBUTION of the thesis.

The key insight that makes this model different from anything published:
Each neighboring agent is tagged with a PROVENANCE FLAG (0=original scene
agent, 1=adversarially inserted agent). The model learns to weight these
differently in its social pooling mechanism — inserted adversarial agents
get higher attention because they represent sudden unexpected obstacles.

Architecture overview:
  1. Ego encoder LSTM   → encodes the ego vehicle's observation history
  2. Neighbor encoder LSTM → encodes each neighbor's observation history
  3. Provenance embedding  → learned 8-dim vector per flag (0 or 1)
  4. Attention pooling     → provenance-modulated attention over neighbors
  5. Decoder LSTM          → predicts future ego trajectory
  6. Loss = ADE + λ * collision penalty

Compare to:
  - Social-LSTM (Alahi et al. 2016): no collision awareness, no provenance
  - Baseline LSTM: no neighbors at all
  - CA-LSTM: collision aware but no provenance distinction
  - DA-CA-LSTM (ours): all of the above + provenance flag

Usage (local test, no GPU needed):
    python src/train_dynamic_aware_model.py --dataset synthetic --epochs 2

Usage (cluster):
    sbatch jobs/02_train_dynamic_aware_model.sh

Author: Parth (d1551) — Master's Thesis, University of Stuttgart
"""

import os
import sys
import argparse
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from typing import Optional, Tuple

# ── Path setup ────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
if DATA_DIR not in sys.path:
    sys.path.insert(0, DATA_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


# ─────────────────────────────────────────────────────────────────────────────
# Model Definition
# ─────────────────────────────────────────────────────────────────────────────

class ProvenanceEmbedding(nn.Module):
    """
    Learns a separate embedding for original (0) vs adversarial (1) agents.

    This is the architectural novelty. A standard social LSTM treats all
    neighbors identically. We give the model an explicit signal about which
    agents appeared adversarially, letting it learn to be more cautious
    around them.
    """
    def __init__(self, embed_dim: int = 8):
        super().__init__()
        # 2 tokens: 0=original, 1=adversarial
        self.embedding = nn.Embedding(num_embeddings=2, embedding_dim=embed_dim)
        # Initialize adversarial embedding slightly larger magnitude
        with torch.no_grad():
            self.embedding.weight[1] = self.embedding.weight[1] * 1.5

    def forward(self, provenance: torch.Tensor) -> torch.Tensor:
        """
        Args:
            provenance: (batch, max_neighbors) float tensor of 0s and 1s
        Returns:
            (batch, max_neighbors, embed_dim)
        """
        prov_long = provenance.long().clamp(0, 1)
        return self.embedding(prov_long)


class NeighborEncoder(nn.Module):
    """LSTM encoder for a single neighbor's trajectory history."""
    def __init__(self, input_dim: int = 2, hidden_dim: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.hidden_dim = hidden_dim

    def forward(self, traj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            traj: (batch * max_nb, obs_len, 2)
        Returns:
            hidden: (batch * max_nb, hidden_dim)
        """
        _, (h_n, _) = self.lstm(traj)
        return h_n.squeeze(0)  # (batch * max_nb, hidden_dim)


class ProvenanceAttentionPooling(nn.Module):
    """
    Pools neighbor encodings into a single social context vector, with
    attention weights modulated by provenance embeddings.

    Higher attention = more influence on ego's future prediction.
    The model learns that adversarial agents (flag=1) should get more
    attention because they represent the most dangerous obstacles.
    """
    def __init__(self, hidden_dim: int = 64, prov_embed_dim: int = 8):
        super().__init__()
        # Attention scorer: takes neighbor encoding + provenance embedding
        self.attn_scorer = nn.Sequential(
            nn.Linear(hidden_dim + prov_embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(
        self,
        neighbor_encodings: torch.Tensor,  # (batch, max_nb, hidden_dim)
        prov_embeddings: torch.Tensor,     # (batch, max_nb, prov_dim)
        mask: torch.Tensor,               # (batch, max_nb)  1=valid, 0=pad
    ) -> torch.Tensor:
        """
        Returns:
            pooled: (batch, hidden_dim) social context vector
        """
        # Concatenate neighbor encoding with its provenance embedding
        combined = torch.cat([neighbor_encodings, prov_embeddings], dim=-1)
        # (batch, max_nb, hidden_dim + prov_dim)

        # Compute raw attention scores
        scores = self.attn_scorer(combined).squeeze(-1)  # (batch, max_nb)

        # Mask out padding slots with large negative value
        scores = scores.masked_fill(mask == 0, -1e9)

        # Softmax over valid neighbors
        attn_weights = torch.softmax(scores, dim=-1)  # (batch, max_nb)

        # Handle edge case: all neighbors are padding (rare but possible)
        all_masked = (mask.sum(dim=-1, keepdim=True) == 0)
        attn_weights = attn_weights.masked_fill(all_masked.expand_as(attn_weights), 0.0)

        # Weighted sum of neighbor encodings
        pooled = (attn_weights.unsqueeze(-1) * neighbor_encodings).sum(dim=1)
        # (batch, hidden_dim)

        return pooled


class DynamicAwareCALSTM(nn.Module):
    """
    Dynamic-Aware Collision-Avoiding LSTM (DA-CA-LSTM)

    The full model. Takes ego observation history, neighbor histories,
    and provenance flags, and predicts the ego's future trajectory.

    The 'dynamic-aware' part: the provenance flags tell the model which
    neighbors are adversarially inserted. The model learns to be more
    cautious around these agents via the attention mechanism.

    The 'collision-avoiding' part: during training, a collision penalty
    term pushes predictions away from neighbor trajectories.
    """

    def __init__(
        self,
        obs_len:        int = 8,
        pred_len:       int = 12,
        input_dim:      int = 2,
        hidden_dim:     int = 128,
        prov_embed_dim: int = 8,
        max_neighbors:  int = 6,
        dropout:        float = 0.1,
    ):
        super().__init__()
        self.obs_len    = obs_len
        self.pred_len   = pred_len
        self.hidden_dim = hidden_dim
        self.max_neighbors = max_neighbors

        # ── Ego encoder ────────────────────────────────────────────────────
        self.ego_encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            dropout=0.0
        )

        # ── Neighbor encoder (shared weights across all neighbors) ─────────
        self.neighbor_encoder = NeighborEncoder(input_dim, hidden_dim)

        # ── Provenance embedding ────────────────────────────────────────────
        self.prov_embedding = ProvenanceEmbedding(prov_embed_dim)

        # ── Provenance-aware attention pooling ─────────────────────────────
        self.attn_pooling = ProvenanceAttentionPooling(hidden_dim, prov_embed_dim)

        # ── Fusion: ego context + social context ──────────────────────────
        # Takes ego hidden state + pooled neighbor context → decoder input
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # ── Decoder LSTM ───────────────────────────────────────────────────
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True
        )

        # ── Output projection ───────────────────────────────────────────────
        self.output_proj = nn.Linear(hidden_dim, input_dim)

        # ── Weight init ─────────────────────────────────────────────────────
        self._init_weights()

    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight_ih' in name or 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
            elif 'weight' in name and param.dim() == 2:
                nn.init.xavier_uniform_(param)

    def forward(
        self,
        obs_traj:     torch.Tensor,   # (batch, obs_len, 2)
        neighbor_obs: torch.Tensor,   # (batch, max_nb, obs_len, 2)
        neighbor_mask: torch.Tensor,  # (batch, max_nb)
        provenance:   torch.Tensor,   # (batch, max_nb) — 0=original, 1=adv
    ) -> torch.Tensor:
        """
        Forward pass.

        Returns:
            pred_traj: (batch, pred_len, 2) predicted future positions
        """
        batch_size = obs_traj.shape[0]

        # ── 1. Encode ego observation ──────────────────────────────────────
        _, (ego_h, ego_c) = self.ego_encoder(obs_traj)
        # ego_h: (1, batch, hidden_dim)

        # ── 2. Encode all neighbors (batch processing) ─────────────────────
        # Reshape to (batch * max_nb, obs_len, 2) for batch processing
        nb_flat = neighbor_obs.view(batch_size * self.max_neighbors,
                                    self.obs_len, 2)
        nb_enc_flat = self.neighbor_encoder(nb_flat)
        # nb_enc_flat: (batch * max_nb, hidden_dim)

        nb_enc = nb_enc_flat.view(batch_size, self.max_neighbors, self.hidden_dim)
        # (batch, max_nb, hidden_dim)

        # ── 3. Get provenance embeddings ────────────────────────────────────
        prov_emb = self.prov_embedding(provenance)
        # (batch, max_nb, prov_embed_dim)

        # ── 4. Provenance-modulated attention pooling ──────────────────────
        social_context = self.attn_pooling(nb_enc, prov_emb, neighbor_mask)
        # (batch, hidden_dim)

        # ── 5. Fuse ego state + social context ────────────────────────────
        ego_context = ego_h.squeeze(0)   # (batch, hidden_dim)
        fused = self.fusion(
            torch.cat([ego_context, social_context], dim=-1)
        )  # (batch, hidden_dim)

        # ── 6. Decode future trajectory ────────────────────────────────────
        # Use fused context as initial hidden state for decoder
        decoder_h = fused.unsqueeze(0)           # (1, batch, hidden_dim)
        decoder_c = torch.zeros_like(decoder_h)  # (1, batch, hidden_dim)

        # Expand fused context to (batch, pred_len, hidden_dim) for decoder input
        decoder_input = fused.unsqueeze(1).expand(-1, self.pred_len, -1)
        # (batch, pred_len, hidden_dim)

        decoder_out, _ = self.decoder(decoder_input, (decoder_h, decoder_c))
        # (batch, pred_len, hidden_dim)

        # ── 7. Project to 2D trajectory ────────────────────────────────────
        pred_traj = self.output_proj(decoder_out)  # (batch, pred_len, 2)

        return pred_traj


# ─────────────────────────────────────────────────────────────────────────────
# Loss Functions
# ─────────────────────────────────────────────────────────────────────────────

def ade_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Average Displacement Error — standard trajectory prediction metric."""
    return torch.norm(pred - target, dim=-1).mean()


def fde_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Final Displacement Error — error at last predicted timestep."""
    return torch.norm(pred[:, -1] - target[:, -1], dim=-1).mean()


def collision_penalty(
    pred_ego: torch.Tensor,       # (batch, pred_len, 2)
    neighbor_fut: torch.Tensor,   # (batch, max_nb, pred_len, 2)
    neighbor_mask: torch.Tensor,  # (batch, max_nb)
    provenance: torch.Tensor,     # (batch, max_nb) — adversarial agents weighted more
    safe_dist: float = 2.0,
    adv_weight: float = 2.0,
) -> torch.Tensor:
    """
    Collision penalty loss term.

    Penalizes predictions that get within safe_dist metres of any neighbor.
    Adversarial agents (provenance=1) carry adv_weight times more penalty —
    this teaches the model to be extra cautious around inserted obstacles.

    Args:
        pred_ego:     predicted ego future trajectory
        neighbor_fut: neighbor future trajectories (ground truth or predicted)
        neighbor_mask: 1 for valid neighbors, 0 for padding
        provenance:   0=original, 1=adversarial
        safe_dist:    minimum safe distance in metres
        adv_weight:   extra penalty multiplier for adversarial agents

    Returns:
        Scalar collision penalty
    """
    batch_size = pred_ego.shape[0]
    total_penalty = torch.tensor(0.0, device=pred_ego.device)
    valid_count = 0

    for nb_idx in range(neighbor_fut.shape[1]):
        # Get mask and provenance for this neighbor slot
        valid = neighbor_mask[:, nb_idx]  # (batch,)
        if valid.sum() == 0:
            continue

        nb_traj = neighbor_fut[:, nb_idx]  # (batch, pred_len, 2)

        # Per-timestep distances between predicted ego and this neighbor
        dists = torch.norm(pred_ego - nb_traj, dim=-1)  # (batch, pred_len)

        # Only penalise when closer than safe_dist
        violation = torch.clamp(safe_dist - dists, min=0.0)  # (batch, pred_len)

        # Mean violation per sample
        per_sample = violation.mean(dim=-1)  # (batch,)

        # Apply provenance weighting
        prov_w = 1.0 + (adv_weight - 1.0) * provenance[:, nb_idx]
        # prov_w = 1.0 for original, adv_weight for adversarial

        # Only count valid neighbors
        weighted = per_sample * prov_w * valid
        total_penalty = total_penalty + weighted.mean()
        valid_count += 1

    if valid_count == 0:
        return torch.tensor(0.0, device=pred_ego.device)

    return total_penalty / valid_count


def combined_loss(
    pred_ego:       torch.Tensor,
    target_fut:     torch.Tensor,
    neighbor_fut:   torch.Tensor,
    neighbor_mask:  torch.Tensor,
    provenance:     torch.Tensor,
    lambda_col:     float = 0.5,
    adv_weight:     float = 2.0,
) -> Tuple[torch.Tensor, dict]:
    """
    Full training loss: ADE + λ * collision_penalty

    Returns:
        total_loss: scalar
        components: dict with individual loss values for logging
    """
    ade   = ade_loss(pred_ego, target_fut)
    col   = collision_penalty(
        pred_ego, neighbor_fut, neighbor_mask, provenance,
        adv_weight=adv_weight
    )
    total = ade + lambda_col * col

    return total, {
        'ade':       ade.item(),
        'collision': col.item(),
        'total':     total.item()
    }


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(
    pred: torch.Tensor,     # (batch, pred_len, 2)
    target: torch.Tensor,   # (batch, pred_len, 2)
    neighbor_fut: torch.Tensor,  # (batch, max_nb, pred_len, 2)
    neighbor_mask: torch.Tensor, # (batch, max_nb)
    collision_threshold: float = 2.0,
) -> dict:
    """Compute ADE, FDE, and collision rate for one batch."""
    with torch.no_grad():
        ade_val = torch.norm(pred - target, dim=-1).mean().item()
        fde_val = torch.norm(pred[:, -1] - target[:, -1], dim=-1).mean().item()

        # Collision rate: % of predictions that come within threshold of any neighbor
        batch_size = pred.shape[0]
        collision_count = 0

        for b in range(batch_size):
            for nb_idx in range(neighbor_fut.shape[1]):
                if neighbor_mask[b, nb_idx] == 0:
                    continue
                dists = torch.norm(
                    pred[b] - neighbor_fut[b, nb_idx], dim=-1
                )  # (pred_len,)
                if dists.min().item() < collision_threshold:
                    collision_count += 1
                    break  # one collision per sample is enough

        collision_rate = collision_count / batch_size

    return {
        'ade': ade_val,
        'fde': fde_val,
        'collision_rate': collision_rate,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic dataset for local testing (no nuScenes needed)
# ─────────────────────────────────────────────────────────────────────────────

class SyntheticDataset(Dataset):
    """Quick synthetic dataset for testing the model locally."""

    def __init__(
        self, n=500, obs_len=8, pred_len=12, max_nb=6, adv_ratio=0.5
    ):
        self.n = n
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.max_nb = max_nb
        torch.manual_seed(42)
        self.samples = []

        for _ in range(n):
            speed = 2.0 + torch.rand(1).item() * 4.0
            obs = torch.stack([
                torch.arange(obs_len, dtype=torch.float32) * speed * 0.5,
                torch.zeros(obs_len)
            ], dim=1)
            fut = torch.stack([
                (obs_len + torch.arange(pred_len, dtype=torch.float32)) * speed * 0.5,
                torch.zeros(pred_len)
            ], dim=1)

            # Neighbors: some original, some adversarial
            nb_obs  = torch.randn(max_nb, obs_len, 2) * 3 + obs.mean(0)
            nb_fut  = torch.randn(max_nb, pred_len, 2) * 3 + fut.mean(0)
            mask    = torch.ones(max_nb)
            prov    = torch.zeros(max_nb)

            # Last slot adversarial (closer to ego)
            n_adv = max(1, int(max_nb * adv_ratio))
            for k in range(n_adv):
                slot = max_nb - 1 - k
                nb_fut[slot] = fut + torch.randn_like(fut) * 0.5
                nb_obs[slot] = obs + torch.randn_like(obs) * 0.5
                prov[slot]   = 1.0

            self.samples.append((obs, fut, nb_obs, nb_fut, mask, prov))

    def __len__(self): return self.n

    def __getitem__(self, idx):
        return self.samples[idx]


# ─────────────────────────────────────────────────────────────────────────────
# Dataset loader factory
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset(args, split: str):
    """
    Load dataset based on args. Handles nuScenes, Argoverse2, and synthetic.
    Returns a Dataset that yields 6-tuples:
        (obs, fut, nb_obs, nb_fut, mask, provenance)
    """
    if args.dataset == 'synthetic':
        return SyntheticDataset(
            n=500 if split == 'train' else 100,
            obs_len=args.obs_len,
            pred_len=args.pred_len,
            max_nb=args.max_neighbors,
        )

    elif args.dataset == 'nuscenes':
        from nuscenes_trajectory_dataset import NuScenesTrajectoryDataset
        from modified_dataset import AdversariallyModifiedDataset

        cache_dir = os.path.join(args.cache_dir, split) if args.cache_dir else None

        base = NuScenesTrajectoryDataset(
            data_root=args.data_root,
            version=args.nuscenes_version,
            split=split,
            obs_len=args.obs_len,
            pred_len=args.pred_len,
            max_neighbors=args.max_neighbors - 1,  # -1 leaves room for adversarial
            cache_file=os.path.join(
                args.cache_dir or '/tmp',
                f'nuscenes_{split}_base.pkl'
            ),
            verbose=(split == 'train'),
        )

        return AdversariallyModifiedDataset(
            base_dataset=base,
            num_insertions=1,
            max_neighbors=args.max_neighbors,
            obs_len=args.obs_len,
            pred_len=args.pred_len,
            cache_dir=cache_dir,
        )

    elif args.dataset == 'argoverse2':
        from argoverse2_dataset import Argoverse2Dataset
        from modified_dataset import AdversariallyModifiedDataset

        cache_dir = os.path.join(args.cache_dir, split) if args.cache_dir else None

        base = Argoverse2Dataset(
            data_root=args.data_root,
            split=split,
            obs_len=args.obs_len,
            pred_len=args.pred_len,
            max_neighbors=args.max_neighbors - 1,
            cache_file=os.path.join(
                args.cache_dir or '/tmp',
                f'argoverse2_{split}_base.pkl'
            ),
            verbose=(split == 'train'),
        )

        return AdversariallyModifiedDataset(
            base_dataset=base,
            num_insertions=1,
            max_neighbors=args.max_neighbors,
            obs_len=args.obs_len,
            pred_len=args.pred_len,
            cache_dir=cache_dir,
        )

    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")


# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, args, device, epoch):
    model.train()
    total_loss = 0.0
    total_ade  = 0.0
    total_col  = 0.0
    n_batches  = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch+1}", leave=False)
    for batch in pbar:
        obs, fut, nb_obs, nb_fut, mask, prov = [t.to(device) for t in batch]

        optimizer.zero_grad()

        pred = model(obs, nb_obs, mask, prov)

        loss, components = combined_loss(
            pred_ego=pred,
            target_fut=fut,
            neighbor_fut=nb_fut,
            neighbor_mask=mask,
            provenance=prov,
            lambda_col=args.lambda_collision,
            adv_weight=args.adv_weight,
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += components['total']
        total_ade  += components['ade']
        total_col  += components['collision']
        n_batches  += 1

        pbar.set_postfix({
            'loss': f"{components['total']:.4f}",
            'ade':  f"{components['ade']:.4f}",
        })

    return {
        'loss':      total_loss / n_batches,
        'ade':       total_ade  / n_batches,
        'collision': total_col  / n_batches,
    }


@torch.no_grad()
def evaluate(model, loader, args, device):
    model.eval()
    all_ade  = []
    all_fde  = []
    all_cr   = []

    for batch in loader:
        obs, fut, nb_obs, nb_fut, mask, prov = [t.to(device) for t in batch]
        pred = model(obs, nb_obs, mask, prov)
        metrics = compute_metrics(pred, fut, nb_fut, mask)
        all_ade.append(metrics['ade'])
        all_fde.append(metrics['fde'])
        all_cr.append(metrics['collision_rate'])

    return {
        'ade':            float(np.mean(all_ade)),
        'fde':            float(np.mean(all_fde)),
        'collision_rate': float(np.mean(all_cr)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(history: dict, output_dir: str):
    """Save training curves as PNG."""
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.patch.set_facecolor('#1a1a2e')

    metrics_to_plot = [
        ('loss',           'Total Loss',     '#E63946'),
        ('val_ade',        'Val ADE (m)',    '#00C2A0'),
        ('val_col_rate',   'Val Collision Rate', '#F5A623'),
    ]

    for ax, (key, label, color) in zip(axes, metrics_to_plot):
        if key in history and history[key]:
            ax.plot(history[key], color=color, linewidth=2)
            ax.set_title(label, color='white')
            ax.set_facecolor('#2E3A59')
            ax.tick_params(colors='white')
            ax.set_xlabel('Epoch', color='white')
            for spine in ax.spines.values():
                spine.set_edgecolor('white')

    plt.tight_layout()
    path = os.path.join(output_dir, 'training_curves.png')
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close()
    print(f"✅ Training curves saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Train Dynamic-Aware CA-LSTM'
    )

    # Dataset
    parser.add_argument('--dataset', default='synthetic',
                        choices=['synthetic', 'nuscenes', 'argoverse2'])
    parser.add_argument('--data_root', default='/data/nuScenes')
    parser.add_argument('--nuscenes_version', default='v1.0-trainval')
    parser.add_argument('--cache_dir', default=None)

    # Model
    parser.add_argument('--obs_len',       type=int,   default=8)
    parser.add_argument('--pred_len',      type=int,   default=12)
    parser.add_argument('--max_neighbors', type=int,   default=6)
    parser.add_argument('--hidden_dim',    type=int,   default=128)
    parser.add_argument('--prov_embed_dim',type=int,   default=8)
    parser.add_argument('--dropout',       type=float, default=0.1)

    # Training
    parser.add_argument('--epochs',           type=int,   default=100)
    parser.add_argument('--batch_size',       type=int,   default=64)
    parser.add_argument('--lr',               type=float, default=1e-3)
    parser.add_argument('--weight_decay',     type=float, default=1e-4)
    parser.add_argument('--lambda_collision', type=float, default=0.5)
    parser.add_argument('--adv_weight',       type=float, default=2.0)
    parser.add_argument('--patience',         type=int,   default=15)
    parser.add_argument('--num_workers',      type=int,   default=0)
    parser.add_argument('--device',           default='auto')

    # Output
    parser.add_argument('--output_dir', default=os.path.join(
        PROJECT_DIR, 'checkpoints', 'da_ca_lstm'
    ))
    parser.add_argument('--save_every', type=int, default=10)

    args = parser.parse_args()

    # ── Device setup ──────────────────────────────────────────────────────
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("Dynamic-Aware CA-LSTM — Training")
    print(f"Dataset:  {args.dataset}")
    print(f"Device:   {device}")
    if device.type == 'cuda':
        print(f"GPU:      {torch.cuda.get_device_name(0)}")
    print(f"Output:   {args.output_dir}")
    print("=" * 60)

    # ── Load datasets ─────────────────────────────────────────────────────
    print("\nLoading datasets...")
    train_ds = load_dataset(args, 'train')
    val_ds   = load_dataset(args, 'val')

    # Mac multiprocessing fix: use num_workers=0
    nw = args.num_workers if device.type == 'cuda' else 0

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        shuffle=True,  num_workers=nw, pin_memory=(device.type == 'cuda')
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size,
        shuffle=False, num_workers=nw, pin_memory=(device.type == 'cuda')
    )

    print(f"✅ Train: {len(train_ds)} samples ({len(train_loader)} batches)")
    print(f"✅ Val:   {len(val_ds)} samples ({len(val_loader)} batches)")

    # ── Build model ───────────────────────────────────────────────────────
    model = DynamicAwareCALSTM(
        obs_len=args.obs_len,
        pred_len=args.pred_len,
        hidden_dim=args.hidden_dim,
        prov_embed_dim=args.prov_embed_dim,
        max_neighbors=args.max_neighbors,
        dropout=args.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n✅ Model: DA-CA-LSTM | Parameters: {n_params:,}")
    print(f"   hidden_dim={args.hidden_dim}, prov_embed={args.prov_embed_dim}")
    print(f"   lambda_collision={args.lambda_collision}, adv_weight={args.adv_weight}")

    # ── Optimizer + scheduler ─────────────────────────────────────────────
    optimizer = optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=7, factor=0.5
    )

    # ── Training loop ─────────────────────────────────────────────────────
    history = {
        'loss': [], 'train_ade': [], 'train_col': [],
        'val_ade': [], 'val_fde': [], 'val_col_rate': []
    }

    best_val_ade = float('inf')
    patience_counter = 0
    start_time = time.time()

    for epoch in range(args.epochs):
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, args, device, epoch
        )

        # Validate
        val_metrics = evaluate(model, val_loader, args, device)

        # Log
        history['loss'].append(train_metrics['loss'])
        history['train_ade'].append(train_metrics['ade'])
        history['train_col'].append(train_metrics['collision'])
        history['val_ade'].append(val_metrics['ade'])
        history['val_fde'].append(val_metrics['fde'])
        history['val_col_rate'].append(val_metrics['collision_rate'])

        scheduler.step(val_metrics['ade'])

        # Console output
        elapsed = (time.time() - start_time) / 60
        print(
            f"Epoch {epoch+1:3d}/{args.epochs} | "
            f"Loss {train_metrics['loss']:.4f} | "
            f"Train ADE {train_metrics['ade']:.4f} | "
            f"Val ADE {val_metrics['ade']:.4f} | "
            f"Val FDE {val_metrics['fde']:.4f} | "
            f"Val CR {val_metrics['collision_rate']:.3f} | "
            f"LR {optimizer.param_groups[0]['lr']:.2e} | "
            f"{elapsed:.1f}min"
        )

        # Save best model
        if val_metrics['ade'] < best_val_ade:
            best_val_ade = val_metrics['ade']
            patience_counter = 0
            torch.save({
                'epoch':       epoch,
                'model_state': model.state_dict(),
                'optim_state': optimizer.state_dict(),
                'val_ade':     best_val_ade,
                'val_fde':     val_metrics['fde'],
                'val_cr':      val_metrics['collision_rate'],
                'args':        vars(args),
            }, os.path.join(args.output_dir, 'best_model.pt'))
            print(f"  ✅ Saved best model (val_ade={best_val_ade:.4f})")
        else:
            patience_counter += 1

        # Periodic checkpoint
        if (epoch + 1) % args.save_every == 0:
            ckpt_path = os.path.join(
                args.output_dir, f'checkpoint_epoch{epoch+1}.pt'
            )
            torch.save({
                'epoch':       epoch,
                'model_state': model.state_dict(),
                'history':     history,
                'args':        vars(args),
            }, ckpt_path)

        # Early stopping
        if patience_counter >= args.patience:
            print(f"\nEarly stopping at epoch {epoch+1} "
                  f"(no improvement for {args.patience} epochs)")
            break

    # ── Save final results ────────────────────────────────────────────────
    total_time = (time.time() - start_time) / 60
    print(f"\n{'='*60}")
    print(f"Training complete in {total_time:.1f} minutes")
    print(f"Best Val ADE: {best_val_ade:.4f}m")

    # Save training history
    history_path = os.path.join(args.output_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)

    # Save config
    config_path = os.path.join(args.output_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)

    # Plot curves
    plot_training_curves(history, args.output_dir)

    # Final summary
    print(f"\nResults saved to: {args.output_dir}")
    print(f"  best_model.pt")
    print(f"  training_history.json")
    print(f"  training_curves.png")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
