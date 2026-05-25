"""
train_challenger.py
===================
Train the Dynamic-Aware CA-LSTM (DA-CA-LSTM) — the novel thesis contribution.

This script:
    1. Loads the base nuScenes cached dataset (from 02_train_nuscenes)
    2. Applies adversarial agent insertion to each sample (with caching)
    3. Trains the DA-CA-LSTM with provenance-aware collision loss
    4. Evaluates against the baseline model and reports comparison metrics

Run on cluster:
    sbatch jobs/03_train_challenger.sh

Run locally (CPU, for debugging):
    python src/training/train_challenger.py --device cpu --epochs 5 --batch_size 16

Author: Parth (st188889), University of Stuttgart
Thesis: Collision-Aware Trajectory Prediction for Modified Driving Scenarios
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
from torch.utils.data import Dataset, DataLoader

# ── Project root setup ────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
sys.path.insert(0, PROJECT_ROOT)


# ─────────────────────────────────────────────────────────────────────────────
# Import the DA-CA-LSTM model
# ─────────────────────────────────────────────────────────────────────────────
try:
    from src.models.dynamic_aware_calstm import DynamicAwareCALSTM, count_parameters
except ImportError:
    # Fallback: try relative import for different project layouts
    sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))
    from models.dynamic_aware_calstm import DynamicAwareCALSTM, count_parameters


# ─────────────────────────────────────────────────────────────────────────────
# Try to import AdversarialInserter; if not available, use inline version
# ─────────────────────────────────────────────────────────────────────────────
try:
    from src.adversarial_inserter import AdversarialInserter
    HAS_INSERTER = True
except ImportError:
    try:
        from adversarial_inserter import AdversarialInserter
        HAS_INSERTER = True
    except ImportError:
        HAS_INSERTER = False


# ─────────────────────────────────────────────────────────────────────────────
# Inline lightweight adversarial insertion (used if main inserter not found)
# This is a simplified version that still produces valid adversarial agents
# ─────────────────────────────────────────────────────────────────────────────
def generate_adversarial_agent(
    ego_future: torch.Tensor,
    obs_len: int = 8,
    pred_len: int = 12,
    dt: float = 0.5,
    num_restarts: int = 5,
    num_iters: int = 150,
    lr: float = 0.05,
) -> dict:
    """
    Generate an adversarial agent trajectory that approaches the ego vehicle.

    Uses gradient-guided optimization (KING-inspired) to find the starting
    position, heading, and speed that bring the agent closest to the ego.

    Args:
        ego_future: (pred_len, 2) — ego ground-truth future positions
        obs_len:    observation timesteps for backward extrapolation
        pred_len:   prediction timesteps (must match ego_future length)
        dt:         seconds per timestep (0.5 for nuScenes at 2Hz)

    Returns:
        dict with keys:
            'obs':  (obs_len, 2)  — adversarial agent observation history
            'fut':  (pred_len, 2) — adversarial agent future trajectory
            'min_dist': float     — closest approach distance to ego
    """
    ego_fut = ego_future.detach().float()
    T = ego_fut.shape[0]

    best_result = None
    best_min_dist = float('inf')

    for restart in range(num_restarts):
        torch.manual_seed(restart * 137 + 42)

        # Random initialisation in a ring around the ego's midpoint
        mid = ego_fut[T // 2]
        angle_init = torch.rand(1).item() * 2 * math.pi
        dist_init = 5.0 + torch.rand(1).item() * 15.0  # 5-20m away

        start_x = nn.Parameter(torch.tensor(mid[0].item() + dist_init * math.cos(angle_init)))
        start_y = nn.Parameter(torch.tensor(mid[1].item() + dist_init * math.sin(angle_init)))
        heading = nn.Parameter(torch.tensor(angle_init + math.pi))  # point toward ego
        speed   = nn.Parameter(torch.tensor(5.0))  # initial 5 m/s

        optimizer = torch.optim.Adam([start_x, start_y, heading, speed], lr=lr)

        for _ in range(num_iters):
            optimizer.zero_grad()

            # Generate trajectory via constant-velocity kinematic model
            s = torch.clamp(speed, 1.0, 12.0)
            vx = s * torch.cos(heading)
            vy = s * torch.sin(heading)
            times = torch.arange(T, dtype=torch.float32) * dt
            xs = start_x + vx * times
            ys = start_y + vy * times
            traj = torch.stack([xs, ys], dim=1)  # (T, 2)

            # Soft-minimum distance to ego (differentiable)
            dists = torch.norm(traj - ego_fut, dim=1)
            sigma = 1.0
            loss = -sigma * torch.logsumexp(-dists / sigma, dim=0)

            loss.backward()
            optimizer.step()

        # Evaluate this restart
        with torch.no_grad():
            s = torch.clamp(speed, 1.0, 12.0)
            vx = s * torch.cos(heading)
            vy = s * torch.sin(heading)
            times_fut = torch.arange(T, dtype=torch.float32) * dt
            xs_fut = start_x + vx * times_fut
            ys_fut = start_y + vy * times_fut
            fut_traj = torch.stack([xs_fut, ys_fut], dim=1)

            # Backward extrapolation for observation history
            times_obs = -torch.arange(obs_len, 0, -1, dtype=torch.float32) * dt
            xs_obs = start_x + vx * times_obs
            ys_obs = start_y + vy * times_obs
            obs_traj = torch.stack([xs_obs, ys_obs], dim=1)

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
# Dataset class for adversarially modified samples
# ─────────────────────────────────────────────────────────────────────────────
class AdversarialDataset(Dataset):
    """
    Wraps base cached samples with adversarial agent insertion.

    Each sample returns:
        obs_traj:    (obs_len, 2)
        fut_traj:    (pred_len, 2)
        nbr_obs:     (max_neighbors, obs_len, 2)
        nbr_fut:     (max_neighbors, pred_len, 2)
        nbr_mask:    (max_neighbors,)
        provenance:  (max_neighbors,)  — 0=original, 1=adversarial
    """

    def __init__(
        self,
        base_samples: list,
        obs_len: int = 8,
        pred_len: int = 12,
        max_neighbors: int = 6,
        cache_path: str = None,
        verbose: bool = True,
    ):
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.max_neighbors = max_neighbors
        self.verbose = verbose

        # Try loading from cache first
        if cache_path and os.path.exists(cache_path):
            if verbose:
                print(f"Loading adversarial dataset from cache: {cache_path}")
            with open(cache_path, 'rb') as f:
                self.samples = pickle.load(f)
            if verbose:
                print(f"✅ Loaded {len(self.samples)} adversarial samples from cache")
            return

        # Generate adversarial samples
        if verbose:
            print(f"Generating adversarial samples for {len(base_samples)} base samples...")

        self.samples = []
        t0 = time.time()

        for i, base_sample in enumerate(base_samples):
            sample = self._process_sample(base_sample)
            self.samples.append(sample)

            if verbose and (i + 1) % 500 == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                eta = (len(base_samples) - i - 1) / max(rate, 0.001)
                print(f"  [{i+1}/{len(base_samples)}] "
                      f"{rate:.1f} samples/s, ETA: {eta/60:.1f} min")

        elapsed = time.time() - t0
        if verbose:
            print(f"✅ Generated {len(self.samples)} adversarial samples "
                  f"in {elapsed:.1f}s ({len(self.samples)/max(elapsed,0.001):.1f}/s)")

        # Save to cache
        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, 'wb') as f:
                pickle.dump(self.samples, f)
            if verbose:
                print(f"Saved adversarial cache to: {cache_path}")

    def _process_sample(self, base_sample) -> tuple:
        """Add an adversarial agent to a base sample."""
        # Parse base sample — handles both tuple and list formats
        if isinstance(base_sample, (list, tuple)):
            if len(base_sample) == 4:
                obs, fut, nb_obs, nb_fut = base_sample
            elif len(base_sample) == 6:
                # Already has mask and provenance
                return base_sample
            else:
                raise ValueError(f"Unexpected sample length: {len(base_sample)}")
        else:
            raise ValueError(f"Unexpected sample type: {type(base_sample)}")

        # Convert to numpy if needed
        obs = np.array(obs, dtype=np.float32)
        fut = np.array(fut, dtype=np.float32)
        nb_obs = np.array(nb_obs, dtype=np.float32)
        nb_fut = np.array(nb_fut, dtype=np.float32)

        # Determine how many original neighbours are valid (non-zero)
        orig_max_nbr = nb_obs.shape[0]
        orig_mask = np.any(np.abs(nb_obs) > 1e-6, axis=(1, 2))  # (orig_max_nbr,)

        # Generate adversarial agent
        ego_future = torch.from_numpy(fut).float()
        adv = generate_adversarial_agent(
            ego_future,
            obs_len=self.obs_len,
            pred_len=self.pred_len,
        )

        # Build extended neighbour arrays with adversarial agent
        new_max = self.max_neighbors
        new_nb_obs = np.zeros((new_max, self.obs_len, 2), dtype=np.float32)
        new_nb_fut = np.zeros((new_max, self.pred_len, 2), dtype=np.float32)
        new_mask = np.zeros(new_max, dtype=np.float32)
        new_prov = np.zeros(new_max, dtype=np.int64)

        # Copy original neighbours (up to new_max - 1, leaving room for adversarial)
        n_orig_copy = min(orig_max_nbr, new_max - 1)
        new_nb_obs[:n_orig_copy] = nb_obs[:n_orig_copy]
        new_nb_fut[:n_orig_copy] = nb_fut[:n_orig_copy]
        new_mask[:n_orig_copy] = orig_mask[:n_orig_copy].astype(np.float32)
        new_prov[:n_orig_copy] = 0  # original agents

        # Place adversarial agent in the last slot
        adv_slot = new_max - 1
        adv_obs = adv['obs']
        adv_fut = adv['fut']

        # Handle shape mismatches gracefully
        obs_steps = min(adv_obs.shape[0], self.obs_len)
        fut_steps = min(adv_fut.shape[0], self.pred_len)
        new_nb_obs[adv_slot, :obs_steps] = adv_obs[:obs_steps]
        new_nb_fut[adv_slot, :fut_steps] = adv_fut[:fut_steps]
        new_mask[adv_slot] = 1.0
        new_prov[adv_slot] = 1  # adversarial

        return (obs, fut, new_nb_obs, new_nb_fut, new_mask, new_prov)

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
# Loss function
# ─────────────────────────────────────────────────────────────────────────────
class ChallengerLoss(nn.Module):
    """
    Combined trajectory + collision loss for DA-CA-LSTM training.

    L = MSE(pred, target) + lambda * collision_penalty(pred, neighbours)

    The collision penalty encourages predictions that maintain safe distance
    from ALL neighbours, with extra weight on adversarial neighbours.
    """

    def __init__(self, lambda_collision: float = 0.5, margin: float = 3.0,
                 adversarial_weight: float = 2.0):
        super().__init__()
        self.lambda_collision = lambda_collision
        self.margin = margin
        self.adversarial_weight = adversarial_weight
        self.mse = nn.MSELoss()

    def forward(
        self,
        pred:       torch.Tensor,
        target:     torch.Tensor,
        nbr_fut:    torch.Tensor,
        nbr_mask:   torch.Tensor,
        provenance: torch.Tensor,
    ) -> tuple:
        """
        Args:
            pred:       (batch, pred_len, 2)
            target:     (batch, pred_len, 2) — ground truth future
            nbr_fut:    (batch, max_nbr, pred_len, 2) — neighbour futures
            nbr_mask:   (batch, max_nbr) — valid neighbours
            provenance: (batch, max_nbr) — 0=original, 1=adversarial

        Returns:
            (total_loss, mse_loss, collision_loss) — all scalar tensors
        """
        mse_loss = self.mse(pred, target)

        if self.lambda_collision == 0:
            return mse_loss, mse_loss, torch.tensor(0.0, device=pred.device)

        # Collision penalty: hinge loss on distance to each neighbour
        # pred: (batch, pred_len, 2) → expand for broadcasting
        pred_exp = pred.unsqueeze(1)  # (batch, 1, pred_len, 2)

        # Distance to each neighbour at each timestep
        dists = torch.norm(pred_exp - nbr_fut, dim=-1)  # (batch, max_nbr, pred_len)

        # Hinge: penalise when closer than margin
        violations = torch.clamp(self.margin - dists, min=0)  # (batch, max_nbr, pred_len)

        # Weight adversarial neighbours more heavily
        weights = torch.ones_like(nbr_mask)  # (batch, max_nbr)
        weights = weights + (provenance.float() * (self.adversarial_weight - 1.0))
        weights = weights * nbr_mask  # zero out invalid

        # Weighted mean collision penalty
        weighted_violations = violations * weights.unsqueeze(-1)
        n_valid = nbr_mask.sum().clamp(min=1)
        collision_loss = weighted_violations.sum() / (n_valid * pred.shape[1])

        total = mse_loss + self.lambda_collision * collision_loss

        return total, mse_loss, collision_loss


# ─────────────────────────────────────────────────────────────────────────────
# Training and evaluation functions
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    total_mse = 0
    total_col = 0
    n_batches = 0

    for batch in loader:
        obs, fut, nb_obs, nb_fut, mask, prov = [b.to(device) for b in batch]

        optimizer.zero_grad()
        pred = model(obs, nb_obs, mask.bool(), prov)

        loss, mse, col = criterion(pred, fut, nb_fut, mask, prov)
        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item()
        total_mse += mse.item()
        total_col += col.item()
        n_batches += 1

    return (total_loss / max(n_batches, 1),
            total_mse / max(n_batches, 1),
            total_col / max(n_batches, 1))


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    total_mse = 0
    total_col = 0
    all_ade = []
    all_fde = []
    all_collisions = 0
    all_samples = 0
    n_batches = 0

    for batch in loader:
        obs, fut, nb_obs, nb_fut, mask, prov = [b.to(device) for b in batch]

        pred = model(obs, nb_obs, mask.bool(), prov)

        loss, mse, col = criterion(pred, fut, nb_fut, mask, prov)
        total_loss += loss.item()
        total_mse += mse.item()
        total_col += col.item()
        n_batches += 1

        # ADE: mean L2 error across all timesteps
        ade = torch.norm(pred - fut, dim=-1).mean(dim=-1)  # (batch,)
        all_ade.extend(ade.cpu().tolist())

        # FDE: L2 error at final timestep
        fde = torch.norm(pred[:, -1] - fut[:, -1], dim=-1)
        all_fde.extend(fde.cpu().tolist())

        # Collision rate: any timestep within margin of any valid neighbour
        pred_exp = pred.unsqueeze(1)
        dists = torch.norm(pred_exp - nb_fut, dim=-1)  # (batch, max_nbr, pred_len)
        min_dists = dists.min(dim=-1).values  # (batch, max_nbr)
        min_dists_masked = min_dists + (1 - mask) * 1e9
        closest = min_dists_masked.min(dim=1).values  # (batch,)
        collisions = (closest < 2.0).sum().item()
        all_collisions += collisions
        all_samples += obs.shape[0]

    avg_ade = np.mean(all_ade) if all_ade else 0
    avg_fde = np.mean(all_fde) if all_fde else 0
    col_rate = all_collisions / max(all_samples, 1) * 100

    return {
        'loss': total_loss / max(n_batches, 1),
        'mse': total_mse / max(n_batches, 1),
        'col': total_col / max(n_batches, 1),
        'ade': avg_ade,
        'fde': avg_fde,
        'collision_rate': col_rate,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='Train DA-CA-LSTM (Challenger)')
    parser.add_argument('--base_cache', type=str, default=None,
                        help='Path to base dataset cache (.pkl)')
    parser.add_argument('--adv_cache', type=str, default=None,
                        help='Path to adversarial dataset cache (.pkl)')
    parser.add_argument('--checkpoint_dir', type=str, default=None,
                        help='Directory to save model checkpoints')
    parser.add_argument('--baseline_checkpoint', type=str, default=None,
                        help='Path to baseline best_model.pt for comparison')
    parser.add_argument('--obs_len', type=int, default=8)
    parser.add_argument('--pred_len', type=int, default=12)
    parser.add_argument('--max_neighbors', type=int, default=6)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--provenance_dim', type=int, default=32)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--lambda_collision', type=float, default=0.5)
    parser.add_argument('--margin', type=float, default=3.0)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--print_every', type=int, default=5)
    args = parser.parse_args()

    # ── Resolve paths ─────────────────────────────────────────────────────
    cache_dir = os.path.join(PROJECT_ROOT, 'data', 'adversarial_cache', 'nuscenes')

    if args.base_cache is None:
        args.base_cache = os.path.join(cache_dir, 'nuscenes_train_base.pkl')

    if args.adv_cache is None:
        args.adv_cache = os.path.join(cache_dir, 'nuscenes_train_adversarial.pkl')

    if args.checkpoint_dir is None:
        args.checkpoint_dir = os.path.join(PROJECT_ROOT, 'checkpoints', 'nuscenes')

    if args.baseline_checkpoint is None:
        args.baseline_checkpoint = os.path.join(args.checkpoint_dir, 'best_model.pt')

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # ── Device ────────────────────────────────────────────────────────────
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    print()
    print("=" * 65)
    print("  DA-CA-LSTM Challenger Training")
    print("  Thesis: Collision-Aware Trajectory Prediction")
    print("=" * 65)
    print(f"  Device:       {device}")
    if device.type == 'cuda':
        print(f"  GPU:          {torch.cuda.get_device_name(0)}")
        print(f"  CUDA:         {torch.version.cuda}")
    print(f"  Epochs:       {args.epochs}")
    print(f"  Batch size:   {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  λ_collision:  {args.lambda_collision}")
    print(f"  Hidden dim:   {args.hidden_dim}")
    print(f"  Provenance:   {args.provenance_dim}d embedding")
    print("=" * 65)

    # ── Load base dataset ─────────────────────────────────────────────────
    print()
    print("Loading datasets...")

    if not os.path.exists(args.base_cache):
        print(f"❌ Base cache not found: {args.base_cache}")
        print("   Run 02_train_nuscenes first to generate the base cache.")
        sys.exit(1)

    with open(args.base_cache, 'rb') as f:
        base_samples = pickle.load(f)
    print(f"  Base samples loaded: {len(base_samples)}")

    # Split into train/val (80/20)
    n_total = len(base_samples)
    n_train = int(n_total * 0.8)
    train_base = base_samples[:n_train]
    val_base = base_samples[n_train:]
    print(f"  Train: {len(train_base)} | Val: {len(val_base)}")

    # ── Create adversarial datasets with caching ──────────────────────────
    train_adv_cache = args.adv_cache.replace('.pkl', '_train.pkl')
    val_adv_cache = args.adv_cache.replace('.pkl', '_val.pkl')

    print()
    train_dataset = AdversarialDataset(
        train_base,
        obs_len=args.obs_len,
        pred_len=args.pred_len,
        max_neighbors=args.max_neighbors,
        cache_path=train_adv_cache,
        verbose=True,
    )

    val_dataset = AdversarialDataset(
        val_base,
        obs_len=args.obs_len,
        pred_len=args.pred_len,
        max_neighbors=args.max_neighbors,
        cache_path=val_adv_cache,
        verbose=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == 'cuda'),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == 'cuda'),
    )

    # ── Build model ───────────────────────────────────────────────────────
    model = DynamicAwareCALSTM(
        obs_len=args.obs_len,
        pred_len=args.pred_len,
        input_dim=2,
        hidden_dim=args.hidden_dim,
        num_layers=2,
        dropout=0.1,
        pooling='max',
        provenance_dim=args.provenance_dim,
    ).to(device)

    n_params = count_parameters(model)
    print()
    print("=" * 65)
    print(f"  Model:      Dynamic-Aware CA-LSTM")
    print(f"  Parameters: {n_params:,}")
    print(f"  Epochs:     {args.epochs}")
    print("=" * 65)

    # ── Loss, optimizer, scheduler ────────────────────────────────────────
    criterion = ChallengerLoss(
        lambda_collision=args.lambda_collision,
        margin=args.margin,
        adversarial_weight=2.0,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=8,
    )

    # ── Training loop ─────────────────────────────────────────────────────
    best_ade = float('inf')
    best_epoch = 0
    history = []

    print()
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_t0 = time.time()

        train_loss, train_mse, train_col = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
        )

        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_metrics['loss'])

        epoch_time = time.time() - epoch_t0

        # Save best model
        if val_metrics['ade'] < best_ade:
            best_ade = val_metrics['ade']
            best_epoch = epoch
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_ade': best_ade,
                'args': vars(args),
            }
            save_path = os.path.join(args.checkpoint_dir, 'best_challenger.pt')
            torch.save(checkpoint, save_path)
            print(f"    Saved best checkpoint (epoch {epoch}, "
                  f"ADE={best_ade:.4f}m, ColRate={val_metrics['collision_rate']:.1f}%)")

        # Print progress
        if epoch % args.print_every == 0 or epoch == 1:
            lr_current = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch:3d}/{args.epochs} | "
                  f"train={train_loss:.4f} (mse={train_mse:.4f}, col={train_col:.4f}) | "
                  f"val_ADE={val_metrics['ade']:.4f}m | "
                  f"val_FDE={val_metrics['fde']:.4f}m | "
                  f"ColRate={val_metrics['collision_rate']:.1f}% | "
                  f"lr={lr_current:.1e} | {epoch_time:.1f}s")

        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_mse': train_mse,
            'train_col': train_col,
            **{f'val_{k}': v for k, v in val_metrics.items()},
        })

    total_time = time.time() - t0

    # ── Final results ─────────────────────────────────────────────────────
    print()
    print("=" * 65)
    print(f"  Training complete: {total_time/60:.1f} minutes")
    print(f"  Best ADE: {best_ade:.4f}m (epoch {best_epoch})")
    print(f"  Best checkpoint: {os.path.join(args.checkpoint_dir, 'best_challenger.pt')}")
    print("=" * 65)

    # Load best model for final evaluation
    checkpoint = torch.load(
        os.path.join(args.checkpoint_dir, 'best_challenger.pt'),
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    final_metrics = evaluate(model, val_loader, criterion, device)

    # ── Compare with baseline if available ────────────────────────────────
    print()
    if os.path.exists(args.baseline_checkpoint):
        print("Loading baseline model for comparison...")
        try:
            baseline_ckpt = torch.load(
                args.baseline_checkpoint,
                map_location=device,
                weights_only=False,
            )
            baseline_ade = baseline_ckpt.get('best_ade',
                           baseline_ckpt.get('val_ade', 'N/A'))
            print(f"  Baseline ADE:    {baseline_ade}")
        except Exception as e:
            print(f"  Could not load baseline: {e}")
            baseline_ade = 'N/A'
    else:
        baseline_ade = 'N/A'
        print("  No baseline checkpoint found for comparison.")

    print()
    print("=" * 65)
    print("  FINAL RESULTS — DA-CA-LSTM (Challenger)")
    print("=" * 65)
    print(f"  ADE:            {final_metrics['ade']:.4f} m")
    print(f"  FDE:            {final_metrics['fde']:.4f} m")
    print(f"  Collision Rate: {final_metrics['collision_rate']:.2f}%")
    print(f"  Val Loss:       {final_metrics['loss']:.4f}")
    print(f"  Baseline ADE:   {baseline_ade}")
    print("=" * 65)

    # Save results
    results = {
        'model': 'DA-CA-LSTM',
        'final_metrics': final_metrics,
        'best_epoch': best_epoch,
        'total_time_minutes': total_time / 60,
        'n_params': n_params,
        'baseline_ade': str(baseline_ade),
        'args': vars(args),
        'history': history,
    }

    results_path = os.path.join(args.checkpoint_dir, 'challenger_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  Results saved to: {results_path}")

    print()
    print("=" * 65)
    print(f"DA-CA-LSTM training done: {time.strftime('%c')}")
    print(f"Best model: {os.path.join(args.checkpoint_dir, 'best_challenger.pt')}")
    print("Next: sbatch jobs/04_evaluate_all.sh")
    print("=" * 65)


if __name__ == "__main__":
    main()
