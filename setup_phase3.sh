#!/bin/bash
# ============================================================
# Phase 3 Setup — Collision-Aware Trajectory Predictor
# ============================================================
# Run from your project root:
#   cd ~/Downloads/MastersThesis/d1551
#   bash setup_phase3.sh
# ============================================================

set -e

echo ""
echo "============================================================"
echo " Phase 3 — Collision-Aware Trajectory Predictor"
echo "============================================================"

mkdir -p src/models
mkdir -p src/training
mkdir -p experiments/collision_aware

touch src/models/__init__.py
touch src/training/__init__.py

# ── collision_loss.py ─────────────────────────────────────────────────────
cat > src/training/collision_loss.py << 'PYEOF'
"""
collision_loss.py
-----------------
Collision penalty loss for the collision-aware trajectory predictor.

The standard MSE loss has no concept of other agents. This module adds a
penalty whenever predicted trajectories come within a safety margin of
neighbouring vehicles.

Penalty formula (hinge on distance):
    penalty_t = max(0, margin - ||pred_t - nbr_t||)^2

Combined training loss:
    total_loss = mse_loss + lambda_collision * collision_loss

Author : Parth (st188889), University of Stuttgart
Thesis : Collision-Aware Trajectory Prediction for Modified Driving Scenarios
"""

import torch
import torch.nn as nn


class CollisionLoss(nn.Module):
    """
    Soft collision penalty between predicted target positions
    and neighbouring vehicle positions.

    Parameters
    ----------
    margin    : float  minimum safe distance in metres (default 3.0)
    reduction : str    'mean' or 'sum'
    """

    def __init__(self, margin: float = 3.0, reduction: str = "mean"):
        super().__init__()
        self.margin    = margin
        self.reduction = reduction

    def forward(
        self,
        pred:      torch.Tensor,
        nbr_hists: torch.Tensor,
        nbr_mask:  torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        pred      : (batch, pred_len, 2)
        nbr_hists : (batch, max_nbr, obs_len, 2)
        nbr_mask  : (batch, max_nbr)  True = real neighbour

        Returns
        -------
        loss : scalar tensor
        """
        # Use last observed neighbour position as their future proxy
        nbr_last_pos = nbr_hists[:, :, -1, :]          # (batch, max_nbr, 2)

        pred_exp = pred.unsqueeze(1)                    # (batch, 1, pred_len, 2)
        nbr_exp  = nbr_last_pos.unsqueeze(2)            # (batch, max_nbr, 1, 2)

        distances = torch.norm(pred_exp - nbr_exp, dim=-1)   # (batch, max_nbr, pred_len)
        penalty   = torch.clamp(self.margin - distances, min=0.0) ** 2

        mask_expanded = nbr_mask.unsqueeze(-1).float()  # (batch, max_nbr, 1)
        penalty = penalty * mask_expanded

        if self.reduction == "mean":
            n_real = nbr_mask.float().sum(dim=-1).clamp(min=1.0)  # (batch,)
            loss   = (penalty.sum(dim=-1).sum(dim=-1) / n_real).mean()
        else:
            loss = penalty.sum()

        return loss


class CombinedTrajectoryLoss(nn.Module):
    """
    MSE trajectory loss + collision penalty.

    total_loss = mse_loss + lambda_collision * collision_loss

    Parameters
    ----------
    lambda_collision : float  weight for collision penalty (default 0.1)
    margin           : float  safety distance in metres (default 3.0)
    """

    def __init__(self, lambda_collision: float = 0.1, margin: float = 3.0):
        super().__init__()
        self.lambda_collision = lambda_collision
        self.mse_loss         = nn.MSELoss()
        self.collision_loss   = CollisionLoss(margin=margin)

    def forward(
        self,
        pred:      torch.Tensor,
        gt:        torch.Tensor,
        nbr_hists: torch.Tensor,
        nbr_mask:  torch.Tensor,
    ) -> tuple:
        """
        Returns
        -------
        total_loss    : scalar tensor  (backpropagate this)
        mse_val       : float          (for logging)
        collision_val : float          (for logging)
        """
        mse_val       = self.mse_loss(pred, gt)
        collision_val = self.collision_loss(pred, nbr_hists, nbr_mask)
        total_loss    = mse_val + self.lambda_collision * collision_val
        return total_loss, mse_val.item(), collision_val.item()
PYEOF

echo "✅ src/training/collision_loss.py"

# ── collision_aware_predictor.py ──────────────────────────────────────────
cat > src/models/collision_aware_predictor.py << 'PYEOF'
"""
collision_aware_predictor.py
-----------------------------
Collision-Aware Trajectory Predictor — core thesis contribution.

Extends the baseline LSTM with:
1. Social context encoding — neighbours' histories are encoded and
   max-pooled into a context vector that informs the decoder
2. Collision-aware loss — predicted trajectories are penalised for
   coming too close to neighbouring vehicles

Architecture:
    Target history ──► Target Encoder (LSTM)
                                │ h_target
    Neighbour histories ──► Shared Neighbour Encoder ──► Max-Pool
                                │ h_social
                        concat([h_target, h_social])
                                │
                            Fusion MLP
                                │
                            Decoder (LSTM)
                                │
                            Output Head (Linear)
                                │
                        prediction (pred_len, 2)

Author : Parth (st188889), University of Stuttgart
Thesis : Collision-Aware Trajectory Prediction for Modified Driving Scenarios
"""

import torch
import torch.nn as nn
from typing import Tuple


class CollisionAwarePredictor(nn.Module):
    """
    Social LSTM trajectory predictor with collision-aware training.

    Parameters
    ----------
    obs_len    : observed timesteps (default 4)
    pred_len   : predicted timesteps (default 6)
    input_dim  : position dimensions, 2 for (x, y)
    hidden_dim : LSTM hidden state size
    num_layers : stacked LSTM layers
    dropout    : dropout between layers
    pooling    : 'max' or 'mean' for social aggregation
    """

    def __init__(
        self,
        obs_len:    int   = 4,
        pred_len:   int   = 6,
        input_dim:  int   = 2,
        hidden_dim: int   = 128,
        num_layers: int   = 2,
        dropout:    float = 0.1,
        pooling:    str   = "max",
    ):
        super().__init__()
        self.obs_len    = obs_len
        self.pred_len   = pred_len
        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pooling    = pooling

        assert pooling in ("max", "mean"), \
            f"pooling must be 'max' or 'mean', got '{pooling}'"

        # Target encoder
        self.target_encoder = nn.LSTM(
            input_size=input_dim, hidden_size=hidden_dim,
            num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Shared neighbour encoder — same weights applied to every neighbour
        self.neighbour_encoder = nn.LSTM(
            input_size=input_dim, hidden_size=hidden_dim,
            num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Fusion MLPs — one for h, one for c (LSTM cell state)
        self.fusion_h = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.fusion_c = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Decoder
        self.decoder = nn.LSTM(
            input_size=input_dim, hidden_size=hidden_dim,
            num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Output projection
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, input_dim),
        )

    def _to_displacements(self, positions: torch.Tensor) -> torch.Tensor:
        """Convert positions to step-by-step displacements."""
        zeros  = torch.zeros(
            *positions.shape[:-2], 1, positions.shape[-1],
            device=positions.device, dtype=positions.dtype
        )
        padded = torch.cat([zeros, positions], dim=-2)
        return padded[..., 1:, :] - padded[..., :-1, :]

    def _encode_target(self, hist: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode target history. Returns h_n, c_n."""
        disps = self._to_displacements(hist)
        _, (h_n, c_n) = self.target_encoder(disps)
        return h_n, c_n

    def _encode_neighbours(
        self,
        nbr_hists: torch.Tensor,
        nbr_mask:  torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode all neighbours and pool to social context vector.

        Returns
        -------
        social_context : (batch, hidden_dim)
        """
        batch_size, max_nbr, obs_len, _ = nbr_hists.shape

        # Process all neighbours in one batch pass
        nbr_flat = nbr_hists.view(batch_size * max_nbr, obs_len, self.input_dim)
        disps    = self._to_displacements(nbr_flat)
        _, (h_n, _) = self.neighbour_encoder(disps)

        # Top layer hidden state: (batch*max_nbr, hidden_dim)
        nbr_enc = h_n[-1].view(batch_size, max_nbr, self.hidden_dim)

        mask = nbr_mask.unsqueeze(-1).float()  # (batch, max_nbr, 1)

        if self.pooling == "max":
            large_neg = -1e9 * (1.0 - mask)
            nbr_enc_for_pool = nbr_enc * mask + large_neg
            social_context = nbr_enc_for_pool.max(dim=1).values
        else:
            n_real = mask.sum(dim=1).clamp(min=1.0)
            social_context = (nbr_enc * mask).sum(dim=1) / n_real

        # Zero out context for samples with no neighbours
        has_nbr = nbr_mask.any(dim=-1).float().unsqueeze(-1)
        return social_context * has_nbr  # (batch, hidden_dim)

    def _fuse(
        self,
        h_t: torch.Tensor,
        c_t: torch.Tensor,
        social: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse target encoding with social context to init decoder."""
        h_top = h_t[-1]  # (batch, hidden_dim)
        c_top = c_t[-1]

        fused_h = self.fusion_h(torch.cat([h_top, social], dim=-1))
        fused_c = self.fusion_c(torch.cat([c_top, social], dim=-1))

        h_init      = h_t.clone()
        c_init      = c_t.clone()
        h_init[-1]  = fused_h
        c_init[-1]  = fused_c

        return h_init, c_init

    def forward(
        self,
        hist:      torch.Tensor,
        nbr_hists: torch.Tensor,
        nbr_mask:  torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        hist      : (batch, obs_len, 2)
        nbr_hists : (batch, max_nbr, obs_len, 2)
        nbr_mask  : (batch, max_nbr)

        Returns
        -------
        pred : (batch, pred_len, 2)
        """
        h_t, c_t = self._encode_target(hist)
        social   = self._encode_neighbours(nbr_hists, nbr_mask)
        h_dec, c_dec = self._fuse(h_t, c_t, social)

        batch_size = hist.size(0)
        decoder_input = torch.zeros(
            batch_size, 1, self.input_dim,
            device=hist.device, dtype=hist.dtype
        )
        hidden = (h_dec, c_dec)

        predictions = []
        for _ in range(self.pred_len):
            dec_out, hidden = self.decoder(decoder_input, hidden)
            step_pred = self.output_head(dec_out.squeeze(1))
            predictions.append(step_pred)
            decoder_input = step_pred.unsqueeze(1)

        return torch.stack(predictions, dim=1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = CollisionAwarePredictor(obs_len=4, pred_len=6, hidden_dim=128)
    hist      = torch.randn(8, 4, 2)
    nbr_hists = torch.randn(8, 10, 4, 2)
    nbr_mask  = torch.ones(8, 10, dtype=torch.bool)
    nbr_mask[:, 5:] = False

    pred = model(hist, nbr_hists, nbr_mask)
    print(f"Output: {tuple(pred.shape)}")
    print(f"Params: {count_parameters(model):,}")
    print("✅ CollisionAwarePredictor OK")
PYEOF

echo "✅ src/models/collision_aware_predictor.py"

# ── 04_train_collision_aware.ipynb ────────────────────────────────────────
python3 - << 'PYEOF'
import json

nb = {
 "cells": [
  {
   "cell_type": "markdown",
   "id": "md_intro",
   "metadata": {},
   "source": [
    "# 04 — Train Collision-Aware Trajectory Predictor\n",
    "\n",
    "This notebook trains the core thesis contribution: a social LSTM that\n",
    "predicts vehicle trajectories while being aware of nearby agents.\n",
    "\n",
    "**Two improvements over the baseline:**\n",
    "1. The model reads neighbour histories (social context) before predicting\n",
    "2. The loss penalises predicted trajectories that collide with neighbours\n",
    "\n",
    "**At the end we compare directly against the baseline:**\n",
    "- ADE / FDE (accuracy)\n",
    "- Collision rate (safety — lower is better, this is the thesis metric)\n",
    "\n",
    "A good collision-aware model should have similar or better ADE/FDE\n",
    "AND a lower collision rate than the baseline."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "id": "cell_imports",
   "metadata": {},
   "outputs": [],
   "source": [
    "import os, sys\n",
    "import numpy as np\n",
    "import matplotlib\n",
    "matplotlib.use('Agg')\n",
    "import matplotlib.pyplot as plt\n",
    "import torch\n",
    "import torch.nn as nn\n",
    "from torch.utils.data import DataLoader\n",
    "import json\n",
    "import time\n",
    "\n",
    "PROJECT_ROOT = os.path.abspath(os.path.join(os.getcwd(), '..'))\n",
    "if PROJECT_ROOT not in sys.path:\n",
    "    sys.path.insert(0, PROJECT_ROOT)\n",
    "\n",
    "NUSCENES_ROOT = os.path.abspath(os.path.join(PROJECT_ROOT, 'data', 'raw', 'v1.0-mini'))\n",
    "\n",
    "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
    "print(f'Device: {device}')\n",
    "print(f'PyTorch: {torch.__version__}')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "id": "cell_data",
   "metadata": {},
   "outputs": [],
   "source": [
    "from src.data.nuscenes_dataset import NuScenesTrajectoryDataset\n",
    "\n",
    "train_ds = NuScenesTrajectoryDataset(\n",
    "    nusc_root=NUSCENES_ROOT, version='v1.0-mini',\n",
    "    obs_len=4, pred_len=6, split='train', verbose=False,\n",
    ")\n",
    "val_ds = NuScenesTrajectoryDataset(\n",
    "    nusc_root=NUSCENES_ROOT, version='v1.0-mini',\n",
    "    obs_len=4, pred_len=6, split='val', verbose=False,\n",
    ")\n",
    "\n",
    "train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=0)\n",
    "val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=0)\n",
    "\n",
    "print(f'Train: {len(train_ds)} samples | Val: {len(val_ds)} samples')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "id": "cell_model",
   "metadata": {},
   "outputs": [],
   "source": [
    "from src.models.collision_aware_predictor import CollisionAwarePredictor, count_parameters\n",
    "from src.training.collision_loss import CombinedTrajectoryLoss\n",
    "\n",
    "model = CollisionAwarePredictor(\n",
    "    obs_len=4, pred_len=6, input_dim=2,\n",
    "    hidden_dim=128, num_layers=2, dropout=0.1,\n",
    "    pooling='max',\n",
    ").to(device)\n",
    "\n",
    "criterion = CombinedTrajectoryLoss(\n",
    "    lambda_collision=0.1,\n",
    "    margin=3.0,\n",
    ")\n",
    "\n",
    "print(model)\n",
    "print(f'\\nTrainable parameters: {count_parameters(model):,}')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "id": "cell_train",
   "metadata": {},
   "outputs": [],
   "source": [
    "# ── Training loop ─────────────────────────────────────────────────────────\n",
    "# We write this directly here (not in Trainer class) so we can log\n",
    "# the collision loss separately from the MSE loss — important for the thesis.\n",
    "\n",
    "optimiser = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)\n",
    "scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(\n",
    "    optimiser, mode='min', factor=0.5, patience=5, verbose=False\n",
    ")\n",
    "\n",
    "CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, 'experiments', 'collision_aware')\n",
    "os.makedirs(CHECKPOINT_DIR, exist_ok=True)\n",
    "\n",
    "N_EPOCHS    = 50\n",
    "PRINT_EVERY = 5\n",
    "\n",
    "history = {\n",
    "    'train_loss': [], 'train_mse': [], 'train_col': [],\n",
    "    'val_loss':   [], 'val_mse':   [], 'val_col':   [],\n",
    "    'val_ade':    [], 'val_fde':   [],\n",
    "}\n",
    "best_val_ade = float('inf')\n",
    "\n",
    "def compute_ade(pred, gt):\n",
    "    return torch.norm(pred - gt, dim=-1).mean().item()\n",
    "\n",
    "def compute_fde(pred, gt):\n",
    "    return torch.norm(pred[:, -1, :] - gt[:, -1, :], dim=-1).mean().item()\n",
    "\n",
    "print(f'Training collision-aware model for {N_EPOCHS} epochs on {device}...')\n",
    "print('=' * 70)\n",
    "\n",
    "for epoch in range(1, N_EPOCHS + 1):\n",
    "    t0 = time.time()\n",
    "\n",
    "    # ── Train ──\n",
    "    model.train()\n",
    "    tr_loss, tr_mse, tr_col, n = 0.0, 0.0, 0.0, 0\n",
    "    for batch in train_loader:\n",
    "        hist  = batch['target_hist'].to(device)\n",
    "        fut   = batch['target_fut'].to(device)\n",
    "        nbrs  = batch['neighbor_hists'].to(device)\n",
    "        mask  = batch['neighbor_mask'].to(device)\n",
    "\n",
    "        optimiser.zero_grad()\n",
    "        pred = model(hist, nbrs, mask)\n",
    "        loss, mse_val, col_val = criterion(pred, fut, nbrs, mask)\n",
    "        loss.backward()\n",
    "        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)\n",
    "        optimiser.step()\n",
    "\n",
    "        tr_loss += loss.item(); tr_mse += mse_val; tr_col += col_val; n += 1\n",
    "    tr_loss /= n; tr_mse /= n; tr_col /= n\n",
    "\n",
    "    # ── Validate ──\n",
    "    model.eval()\n",
    "    vl_loss, vl_mse, vl_col, vl_ade, vl_fde, n = 0.0, 0.0, 0.0, 0.0, 0.0, 0\n",
    "    with torch.no_grad():\n",
    "        for batch in val_loader:\n",
    "            hist  = batch['target_hist'].to(device)\n",
    "            fut   = batch['target_fut'].to(device)\n",
    "            nbrs  = batch['neighbor_hists'].to(device)\n",
    "            mask  = batch['neighbor_mask'].to(device)\n",
    "\n",
    "            pred = model(hist, nbrs, mask)\n",
    "            loss, mse_val, col_val = criterion(pred, fut, nbrs, mask)\n",
    "\n",
    "            vl_loss += loss.item(); vl_mse += mse_val; vl_col += col_val\n",
    "            vl_ade  += compute_ade(pred, fut)\n",
    "            vl_fde  += compute_fde(pred, fut)\n",
    "            n += 1\n",
    "    vl_loss /= n; vl_mse /= n; vl_col /= n; vl_ade /= n; vl_fde /= n\n",
    "\n",
    "    scheduler.step(vl_loss)\n",
    "\n",
    "    for k, v in [('train_loss', tr_loss), ('train_mse', tr_mse), ('train_col', tr_col),\n",
    "                 ('val_loss',   vl_loss), ('val_mse',   vl_mse), ('val_col',   vl_col),\n",
    "                 ('val_ade',    vl_ade),  ('val_fde',   vl_fde)]:\n",
    "        history[k].append(v)\n",
    "\n",
    "    # Save best\n",
    "    if vl_ade < best_val_ade:\n",
    "        best_val_ade = vl_ade\n",
    "        torch.save({\n",
    "            'epoch': epoch, 'val_ade': vl_ade,\n",
    "            'model_state_dict': model.state_dict(),\n",
    "        }, os.path.join(CHECKPOINT_DIR, 'checkpoint_best.pt'))\n",
    "        print(f'    💾 Best model saved (ADE: {vl_ade:.4f}m)')\n",
    "\n",
    "    if epoch % PRINT_EVERY == 0:\n",
    "        print(\n",
    "            f'Epoch {epoch:3d}/{N_EPOCHS} | '\n",
    "            f'loss: {tr_loss:.4f} | '\n",
    "            f'mse: {vl_mse:.4f} col: {vl_col:.4f} | '\n",
    "            f'ADE: {vl_ade:.4f}m FDE: {vl_fde:.4f}m | '\n",
    "            f'{time.time()-t0:.1f}s'\n",
    "        )\n",
    "\n",
    "with open(os.path.join(CHECKPOINT_DIR, 'training_history.json'), 'w') as f:\n",
    "    json.dump(history, f, indent=2)\n",
    "\n",
    "print('=' * 70)\n",
    "print(f'✅ Training complete! Best val ADE: {best_val_ade:.4f}m')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "id": "cell_curves",
   "metadata": {},
   "outputs": [],
   "source": [
    "# ── Training curves ───────────────────────────────────────────────────────\n",
    "epochs = range(1, len(history['train_loss']) + 1)\n",
    "\n",
    "fig, axes = plt.subplots(2, 3, figsize=(18, 10))\n",
    "\n",
    "axes[0,0].plot(epochs, history['train_loss'], color='steelblue', label='Train')\n",
    "axes[0,0].plot(epochs, history['val_loss'],   color='tomato',    label='Val')\n",
    "axes[0,0].set_title('Total Loss'); axes[0,0].legend(); axes[0,0].grid(True, alpha=0.3)\n",
    "\n",
    "axes[0,1].plot(epochs, history['train_mse'], color='steelblue', label='Train MSE')\n",
    "axes[0,1].plot(epochs, history['val_mse'],   color='tomato',    label='Val MSE')\n",
    "axes[0,1].set_title('MSE Loss (trajectory accuracy)'); axes[0,1].legend(); axes[0,1].grid(True, alpha=0.3)\n",
    "\n",
    "axes[0,2].plot(epochs, history['train_col'], color='darkorange', label='Train')\n",
    "axes[0,2].plot(epochs, history['val_col'],   color='gold',       label='Val')\n",
    "axes[0,2].set_title('Collision Penalty (should decrease)'); axes[0,2].legend(); axes[0,2].grid(True, alpha=0.3)\n",
    "\n",
    "axes[1,0].plot(epochs, history['val_ade'], color='seagreen')\n",
    "axes[1,0].set_title('Val ADE (lower is better)'); axes[1,0].set_ylabel('m'); axes[1,0].grid(True, alpha=0.3)\n",
    "\n",
    "axes[1,1].plot(epochs, history['val_fde'], color='purple')\n",
    "axes[1,1].set_title('Val FDE (lower is better)'); axes[1,1].set_ylabel('m'); axes[1,1].grid(True, alpha=0.3)\n",
    "\n",
    "# Blank panel — reserved for comparison chart\n",
    "axes[1,2].axis('off')\n",
    "\n",
    "for ax in axes.flatten():\n",
    "    ax.set_xlabel('Epoch')\n",
    "\n",
    "plt.suptitle('Collision-Aware Predictor — Training Curves', fontsize=14)\n",
    "plt.tight_layout()\n",
    "save_path = os.path.join(os.getcwd(), 'collision_aware_training_curves.png')\n",
    "plt.savefig(save_path, dpi=150, bbox_inches='tight')\n",
    "print(f'✅ Saved: {save_path}')\n",
    "print(f'Best val ADE: {min(history[\"val_ade\"]):.4f}m')\n",
    "print(f'Best val FDE: {min(history[\"val_fde\"]):.4f}m')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "id": "cell_compare",
   "metadata": {},
   "outputs": [],
   "source": [
    "# ── Head-to-head comparison: Baseline vs Collision-Aware ─────────────────\n",
    "# Load baseline history\n",
    "baseline_history_path = os.path.join(\n",
    "    PROJECT_ROOT, 'experiments', 'baseline_lstm', 'training_history.json'\n",
    ")\n",
    "with open(baseline_history_path) as f:\n",
    "    baseline_history = json.load(f)\n",
    "\n",
    "epochs_b = range(1, len(baseline_history['val_ade']) + 1)\n",
    "epochs_c = range(1, len(history['val_ade']) + 1)\n",
    "\n",
    "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
    "\n",
    "axes[0].plot(epochs_b, baseline_history['val_ade'], color='tomato',   lw=2, label='Baseline LSTM')\n",
    "axes[0].plot(epochs_c, history['val_ade'],          color='seagreen', lw=2, label='Collision-Aware')\n",
    "axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('ADE (m)')\n",
    "axes[0].set_title('Validation ADE: Baseline vs Collision-Aware')\n",
    "axes[0].legend(); axes[0].grid(True, alpha=0.3)\n",
    "\n",
    "axes[1].plot(epochs_b, baseline_history['val_fde'], color='tomato',   lw=2, label='Baseline LSTM')\n",
    "axes[1].plot(epochs_c, history['val_fde'],          color='seagreen', lw=2, label='Collision-Aware')\n",
    "axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('FDE (m)')\n",
    "axes[1].set_title('Validation FDE: Baseline vs Collision-Aware')\n",
    "axes[1].legend(); axes[1].grid(True, alpha=0.3)\n",
    "\n",
    "plt.suptitle('Model Comparison — nuScenes v1.0-mini', fontsize=13)\n",
    "plt.tight_layout()\n",
    "save_path = os.path.join(os.getcwd(), 'model_comparison.png')\n",
    "plt.savefig(save_path, dpi=150, bbox_inches='tight')\n",
    "print(f'✅ Saved: {save_path}')\n",
    "\n",
    "# Print summary table\n",
    "print()\n",
    "print('=' * 50)\n",
    "print(f'{\"Model\":25s} {\"Best ADE\":>10s} {\"Best FDE\":>10s}')\n",
    "print('-' * 50)\n",
    "print(f'{\"Baseline LSTM\":25s} {min(baseline_history[\"val_ade\"]):>9.4f}m {min(baseline_history[\"val_fde\"]):>9.4f}m')\n",
    "print(f'{\"Collision-Aware\":25s} {min(history[\"val_ade\"]):>9.4f}m {min(history[\"val_fde\"]):>9.4f}m')\n",
    "print('=' * 50)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "id": "cell_collision_rate",
   "metadata": {},
   "outputs": [],
   "source": [
    "# ── Collision rate evaluation ─────────────────────────────────────────────\n",
    "# This is the key safety metric of the thesis.\n",
    "# We count how often a model's predicted trajectory comes within\n",
    "# 2.0m of a neighbour vehicle (a near-miss or collision).\n",
    "\n",
    "from src.models.lstm_predictor import LSTMPredictor\n",
    "\n",
    "COLLISION_THRESHOLD = 2.0  # metres\n",
    "\n",
    "def compute_collision_rate(model, loader, device, threshold=2.0):\n",
    "    \"\"\"Fraction of predicted timesteps with a near-collision.\"\"\"\n",
    "    model.eval()\n",
    "    total_steps, collision_steps = 0, 0\n",
    "\n",
    "    with torch.no_grad():\n",
    "        for batch in loader:\n",
    "            nbrs  = batch['neighbor_hists'].to(device)  # (B, max_nbr, obs_len, 2)\n",
    "            mask  = batch['neighbor_mask'].to(device)   # (B, max_nbr)\n",
    "\n",
    "            # Get predictions\n",
    "            hist  = batch['target_hist'].to(device)\n",
    "            if hasattr(model, 'neighbour_encoder'):\n",
    "                pred = model(hist, nbrs, mask)\n",
    "            else:\n",
    "                pred = model(hist)\n",
    "\n",
    "            # pred: (B, pred_len, 2)\n",
    "            # Use last observed neighbour position as proxy\n",
    "            nbr_last = nbrs[:, :, -1, :]  # (B, max_nbr, 2)\n",
    "\n",
    "            pred_exp    = pred.unsqueeze(1)     # (B, 1, pred_len, 2)\n",
    "            nbr_exp     = nbr_last.unsqueeze(2) # (B, max_nbr, 1, 2)\n",
    "            dists       = torch.norm(pred_exp - nbr_exp, dim=-1)  # (B, max_nbr, pred_len)\n",
    "\n",
    "            mask_exp    = mask.unsqueeze(-1)    # (B, max_nbr, 1)\n",
    "            dists_masked = dists * mask_exp.float() + 1e6 * (~mask_exp).float()\n",
    "\n",
    "            # Min distance to any neighbour at each timestep\n",
    "            min_dists = dists_masked.min(dim=1).values  # (B, pred_len)\n",
    "\n",
    "            has_nbr = mask.any(dim=-1)  # (B,)\n",
    "            if has_nbr.any():\n",
    "                valid_min = min_dists[has_nbr]\n",
    "                collision_steps += (valid_min < threshold).sum().item()\n",
    "                total_steps     += valid_min.numel()\n",
    "\n",
    "    if total_steps == 0:\n",
    "        return 0.0\n",
    "    return collision_steps / total_steps\n",
    "\n",
    "\n",
    "# Load baseline model\n",
    "baseline_model = LSTMPredictor(obs_len=4, pred_len=6, hidden_dim=128, num_layers=2).to(device)\n",
    "baseline_ckpt  = os.path.join(PROJECT_ROOT, 'experiments', 'baseline_lstm', 'checkpoint_best.pt')\n",
    "baseline_state = torch.load(baseline_ckpt, map_location=device)\n",
    "baseline_model.load_state_dict(baseline_state['model_state_dict'])\n",
    "\n",
    "# Load collision-aware model\n",
    "ca_ckpt  = os.path.join(CHECKPOINT_DIR, 'checkpoint_best.pt')\n",
    "ca_state = torch.load(ca_ckpt, map_location=device)\n",
    "model.load_state_dict(ca_state['model_state_dict'])\n",
    "\n",
    "baseline_col_rate = compute_collision_rate(baseline_model, val_loader, device, COLLISION_THRESHOLD)\n",
    "ca_col_rate       = compute_collision_rate(model,          val_loader, device, COLLISION_THRESHOLD)\n",
    "\n",
    "print('=' * 55)\n",
    "print(f'Collision Rate Evaluation (threshold = {COLLISION_THRESHOLD}m)')\n",
    "print('=' * 55)\n",
    "print(f'{\"Model\":25s} {\"Collision Rate\":>15s}')\n",
    "print('-' * 55)\n",
    "print(f'{\"Baseline LSTM\":25s} {baseline_col_rate:>14.2%}')\n",
    "print(f'{\"Collision-Aware\":25s} {ca_col_rate:>14.2%}')\n",
    "print('=' * 55)\n",
    "\n",
    "reduction = (baseline_col_rate - ca_col_rate) / baseline_col_rate * 100 if baseline_col_rate > 0 else 0\n",
    "print(f'\\nCollision rate reduction: {reduction:.1f}%')\n",
    "print('(Positive = collision-aware model is safer)')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "id": "cell_vis_preds",
   "metadata": {},
   "outputs": [],
   "source": [
    "# ── Visual comparison: predictions side by side ───────────────────────────\n",
    "baseline_model.eval()\n",
    "model.eval()\n",
    "\n",
    "val_batch = next(iter(val_loader))\n",
    "hist  = val_batch['target_hist'].to(device)\n",
    "fut   = val_batch['target_fut'].to(device)\n",
    "nbrs  = val_batch['neighbor_hists'].to(device)\n",
    "mask  = val_batch['neighbor_mask'].to(device)\n",
    "\n",
    "with torch.no_grad():\n",
    "    pred_baseline = baseline_model(hist).cpu().numpy()\n",
    "    pred_ca       = model(hist, nbrs, mask).cpu().numpy()\n",
    "\n",
    "hist_np = hist.cpu().numpy()\n",
    "fut_np  = fut.cpu().numpy()\n",
    "nbrs_np = nbrs.cpu().numpy()\n",
    "mask_np = mask.cpu().numpy()\n",
    "\n",
    "fig, axes = plt.subplots(2, 4, figsize=(20, 10))\n",
    "\n",
    "for i in range(4):\n",
    "    for row, (pred_np, title, color) in enumerate([\n",
    "        (pred_baseline, 'Baseline LSTM',    'tomato'),\n",
    "        (pred_ca,       'Collision-Aware',  'seagreen'),\n",
    "    ]):\n",
    "        ax = axes[row, i]\n",
    "\n",
    "        # Neighbours\n",
    "        for j in range(mask_np.shape[1]):\n",
    "            if mask_np[i, j]:\n",
    "                ax.plot(nbrs_np[i, j, :, 0], nbrs_np[i, j, :, 1],\n",
    "                        'o-', color='#cccccc', lw=1, ms=3, zorder=1)\n",
    "\n",
    "        ax.plot(hist_np[i, :, 0], hist_np[i, :, 1],\n",
    "                'o-', color='steelblue', lw=2, ms=5, label='History')\n",
    "        ax.plot(fut_np[i, :, 0], fut_np[i, :, 1],\n",
    "                's--', color='black', lw=1.5, ms=4, label='GT')\n",
    "        ax.plot(pred_np[i, :, 0], pred_np[i, :, 1],\n",
    "                'd--', color=color, lw=2, ms=5, label=title)\n",
    "        ax.scatter([0], [0], color='black', s=60, zorder=5)\n",
    "\n",
    "        ade_i = float(np.mean(np.sqrt(np.sum((pred_np[i] - fut_np[i])**2, axis=-1))))\n",
    "        ax.set_title(f'{title} | ADE: {ade_i:.2f}m', fontsize=9)\n",
    "        ax.set_xlabel('x (m)', fontsize=8)\n",
    "        ax.set_ylabel('y (m)', fontsize=8)\n",
    "        ax.legend(fontsize=6)\n",
    "        ax.grid(True, alpha=0.3)\n",
    "        ax.set_aspect('equal')\n",
    "\n",
    "plt.suptitle('Baseline vs Collision-Aware Predictions\\n'\n",
    "             'Grey = neighbour histories, Blue = target history, Black = GT future',\n",
    "             fontsize=12)\n",
    "plt.tight_layout()\n",
    "save_path = os.path.join(os.getcwd(), 'side_by_side_comparison.png')\n",
    "plt.savefig(save_path, dpi=150, bbox_inches='tight')\n",
    "print(f'✅ Saved: {save_path}')"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {"display_name": "env", "language": "python", "name": "python3"},
  "language_info": {
   "codemirror_mode": {"name": "ipython", "version": 3},
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "pygments_lexer": "ipython3",
   "version": "3.11.4"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}

with open("notebooks/04_train_collision_aware.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print("✅ notebooks/04_train_collision_aware.ipynb")
PYEOF

echo ""
echo "============================================================"
echo "✅ Phase 3 setup complete! Files created:"
echo "   src/training/collision_loss.py"
echo "   src/models/collision_aware_predictor.py"
echo "   notebooks/04_train_collision_aware.ipynb"
echo "   experiments/collision_aware/  (ready for checkpoints)"
echo ""
echo "Next: open notebooks/04_train_collision_aware.ipynb in VS Code"
echo "      and run all cells top to bottom"
echo "============================================================"
