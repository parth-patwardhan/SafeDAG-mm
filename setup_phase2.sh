#!/bin/bash
# Run from your project root:
# cd ~/Downloads/MastersThesis/d1551
# bash setup_phase2.sh

set -e  # stop on any error

echo "Setting up Phase 2 — Baseline LSTM Model"
echo "========================================="

# Create folders if they don't exist
mkdir -p src/models
mkdir -p src/training
mkdir -p experiments/baseline_lstm

# Create __init__.py files so Python treats these as packages
touch src/models/__init__.py
touch src/training/__init__.py

# ── lstm_predictor.py ─────────────────────────────────────────────────────
cat > src/models/lstm_predictor.py << 'PYEOF'
"""
lstm_predictor.py
-----------------
Baseline LSTM-based trajectory predictor.

Architecture:
    history (obs_len, 2)
        │
    Encoder LSTM  — reads past positions, produces hidden state
        │
    Decoder LSTM  — autoregressively generates future positions
        │
    Linear Head   — projects hidden dim to (x, y)
        │
    prediction (pred_len, 2)

Author : Parth (st188889), University of Stuttgart
Thesis : Collision-Aware Trajectory Prediction for Modified Driving Scenarios
"""

import torch
import torch.nn as nn
from typing import Tuple


class LSTMPredictor(nn.Module):
    """
    Sequence-to-sequence LSTM trajectory predictor.

    Parameters
    ----------
    obs_len    : observed past timesteps (default 4 = 2 seconds at 2 Hz)
    pred_len   : future timesteps to predict (default 6 = 3 seconds)
    input_dim  : position feature size, 2 for (x, y)
    hidden_dim : LSTM hidden state size
    num_layers : stacked LSTM layers
    dropout    : dropout between LSTM layers
    """

    def __init__(
        self,
        obs_len:    int   = 4,
        pred_len:   int   = 6,
        input_dim:  int   = 2,
        hidden_dim: int   = 128,
        num_layers: int   = 2,
        dropout:    float = 0.1,
    ):
        super().__init__()
        self.obs_len    = obs_len
        self.pred_len   = pred_len
        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.encoder = nn.LSTM(
            input_size  = input_dim,
            hidden_size = hidden_dim,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )

        self.decoder = nn.LSTM(
            input_size  = input_dim,
            hidden_size = hidden_dim,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )

        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, input_dim),
        )

    def _to_displacements(self, positions: torch.Tensor) -> torch.Tensor:
        """Convert absolute positions to step-by-step displacements."""
        zeros = torch.zeros(
            positions.size(0), 1, positions.size(2),
            device=positions.device, dtype=positions.dtype
        )
        padded = torch.cat([zeros, positions], dim=1)
        return padded[:, 1:, :] - padded[:, :-1, :]

    def forward(self, hist: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        hist : (batch, obs_len, 2)  normalised past positions

        Returns
        -------
        pred : (batch, pred_len, 2)  predicted future positions
        """
        # Encode history
        displacements = self._to_displacements(hist)
        _, enc_hidden = self.encoder(displacements)

        # Decode future autoregressively
        batch_size = hist.size(0)
        decoder_input = torch.zeros(
            batch_size, 1, self.input_dim,
            device=hist.device, dtype=hist.dtype
        )
        hidden = enc_hidden

        predictions = []
        for _ in range(self.pred_len):
            dec_out, hidden = self.decoder(decoder_input, hidden)
            step_pred = self.output_head(dec_out.squeeze(1))  # (batch, 2)
            predictions.append(step_pred)
            decoder_input = step_pred.unsqueeze(1)

        return torch.stack(predictions, dim=1)  # (batch, pred_len, 2)


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = LSTMPredictor(obs_len=4, pred_len=6, hidden_dim=128, num_layers=2)
    dummy = torch.randn(8, 4, 2)
    out   = model(dummy)
    print(f"Input : {tuple(dummy.shape)}")
    print(f"Output: {tuple(out.shape)}")
    print(f"Params: {count_parameters(model):,}")
    print("✅ LSTMPredictor OK")
PYEOF

echo "✅ src/models/lstm_predictor.py"

# ── trainer.py ────────────────────────────────────────────────────────────
cat > src/training/trainer.py << 'PYEOF'
"""
trainer.py
----------
Training and evaluation loop for trajectory prediction models.

Handles: training loop, loss, ADE/FDE metrics, checkpointing, logging.
Auto-detects device: CUDA (uni GPU server) or CPU (local Mac).

Metrics
-------
ADE : Average Displacement Error — mean L2 distance across all future steps (metres)
FDE : Final Displacement Error   — L2 distance at the last predicted step (metres)

Author : Parth (st188889), University of Stuttgart
Thesis : Collision-Aware Trajectory Prediction for Modified Driving Scenarios
"""

import os
import time
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple, Optional


def compute_ade(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """
    Average Displacement Error.
    pred, gt : (batch, pred_len, 2)
    """
    return torch.norm(pred - gt, dim=-1).mean().item()


def compute_fde(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """
    Final Displacement Error.
    pred, gt : (batch, pred_len, 2)
    """
    return torch.norm(pred[:, -1, :] - gt[:, -1, :], dim=-1).mean().item()


class Trainer:
    """
    Training loop for trajectory prediction models.

    Parameters
    ----------
    model          : nn.Module    model to train
    train_loader   : DataLoader
    val_loader     : DataLoader
    lr             : float        learning rate
    weight_decay   : float        L2 regularisation
    checkpoint_dir : str          folder to save checkpoints and history
    device         : str or None  'cuda', 'cpu', or None (auto-detect)
    """

    def __init__(
        self,
        model:          nn.Module,
        train_loader:   DataLoader,
        val_loader:     DataLoader,
        lr:             float = 1e-3,
        weight_decay:   float = 1e-4,
        checkpoint_dir: str   = "experiments/baseline_lstm",
        device:         Optional[str] = None,
    ):
        if device is not None:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            print(f"🖥️  GPU: {torch.cuda.get_device_name(0)}")
        else:
            self.device = torch.device("cpu")
            print("💻 CPU (connect to uni server for GPU training)")

        self.model        = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader   = val_loader

        self.optimiser = torch.optim.Adam(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimiser, mode="min", factor=0.5, patience=5, verbose=False
        )
        self.criterion = nn.MSELoss()

        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

        self.history: Dict[str, List[float]] = {
            "train_loss": [], "val_loss": [], "val_ade": [], "val_fde": []
        }
        self.best_val_ade = float("inf")

    def _train_epoch(self) -> float:
        self.model.train()
        total_loss, n = 0.0, 0
        for batch in self.train_loader:
            hist = batch["target_hist"].to(self.device)
            fut  = batch["target_fut"].to(self.device)
            self.optimiser.zero_grad()
            pred = self.model(hist)
            loss = self.criterion(pred, fut)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimiser.step()
            total_loss += loss.item()
            n += 1
        return total_loss / n

    def _validate(self) -> Tuple[float, float, float]:
        self.model.eval()
        total_loss, total_ade, total_fde, n = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for batch in self.val_loader:
                hist = batch["target_hist"].to(self.device)
                fut  = batch["target_fut"].to(self.device)
                pred = self.model(hist)
                total_loss += self.criterion(pred, fut).item()
                total_ade  += compute_ade(pred, fut)
                total_fde  += compute_fde(pred, fut)
                n += 1
        return total_loss / n, total_ade / n, total_fde / n

    def _save_checkpoint(self, epoch: int, val_ade: float, is_best: bool):
        state = {
            "epoch": epoch, "val_ade": val_ade,
            "model_state_dict":     self.model.state_dict(),
            "optimiser_state_dict": self.optimiser.state_dict(),
        }
        torch.save(state, os.path.join(self.checkpoint_dir, "checkpoint_latest.pt"))
        if is_best:
            torch.save(state, os.path.join(self.checkpoint_dir, "checkpoint_best.pt"))
            print(f"    💾 Best model saved (ADE: {val_ade:.4f}m)")

    def load_best_checkpoint(self):
        path = os.path.join(self.checkpoint_dir, "checkpoint_best.pt")
        if not os.path.exists(path):
            print("No checkpoint found.")
            return
        state = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state["model_state_dict"])
        print(f"✅ Loaded best checkpoint — epoch {state['epoch']}, "
              f"ADE: {state['val_ade']:.4f}m")

    def train(self, n_epochs: int = 50, print_every: int = 5) -> Dict:
        print(f"\n{'='*60}")
        print(f"  Training  : {n_epochs} epochs")
        print(f"  Device    : {self.device}")
        print(f"  Train batches: {len(self.train_loader)}")
        print(f"  Val   batches: {len(self.val_loader)}")
        print(f"{'='*60}\n")

        for epoch in range(1, n_epochs + 1):
            t0 = time.time()
            train_loss = self._train_epoch()
            val_loss, val_ade, val_fde = self._validate()
            self.scheduler.step(val_loss)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_ade"].append(val_ade)
            self.history["val_fde"].append(val_fde)

            is_best = val_ade < self.best_val_ade
            if is_best:
                self.best_val_ade = val_ade
            self._save_checkpoint(epoch, val_ade, is_best)

            if epoch % print_every == 0:
                print(
                    f"Epoch {epoch:3d}/{n_epochs} | "
                    f"train: {train_loss:.4f} | "
                    f"val: {val_loss:.4f} | "
                    f"ADE: {val_ade:.4f}m | "
                    f"FDE: {val_fde:.4f}m | "
                    f"{time.time()-t0:.1f}s"
                )

        history_path = os.path.join(self.checkpoint_dir, "training_history.json")
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)

        print(f"\n✅ Training complete! Best val ADE: {self.best_val_ade:.4f}m")
        print(f"   History saved: {history_path}\n")
        return self.history
PYEOF

echo "✅ src/training/trainer.py"

# ── 03_train_baseline.ipynb ───────────────────────────────────────────────
python3 - << 'PYEOF'
import json

nb = {
 "cells": [
  {
   "cell_type": "markdown",
   "id": "md_intro",
   "metadata": {},
   "source": [
    "# 03 — Train Baseline LSTM Trajectory Predictor\n",
    "\n",
    "Trains the first real model of the thesis — a seq2seq LSTM that predicts\n",
    "vehicle trajectories from observed history.\n",
    "\n",
    "**Locally (Mac CPU):** ~5-10 minutes for 50 epochs. Good for debugging.\n",
    "**Uni GPU server:** auto-detected, same code, under 2 minutes.\n",
    "\n",
    "Expected results: val ADE ~ 1.0–2.5m, FDE higher than ADE.\n",
    "These numbers are the baseline to beat with the collision-aware model."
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
    "from torch.utils.data import DataLoader\n",
    "\n",
    "PROJECT_ROOT = os.path.abspath(os.path.join(os.getcwd(), '..'))\n",
    "if PROJECT_ROOT not in sys.path:\n",
    "    sys.path.insert(0, PROJECT_ROOT)\n",
    "\n",
    "NUSCENES_ROOT = os.path.abspath(os.path.join(PROJECT_ROOT, 'data', 'raw', 'v1.0-mini'))\n",
    "\n",
    "print(f'Project root  : {PROJECT_ROOT}')\n",
    "print(f'PyTorch       : {torch.__version__}')\n",
    "print(f'CUDA available: {torch.cuda.is_available()}')\n",
    "print(f'Device        : {\"cuda\" if torch.cuda.is_available() else \"cpu\"}')"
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
    "# num_workers=0 is required on Mac — do not change\n",
    "train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=0)\n",
    "val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=0)\n",
    "\n",
    "print(f'Train: {len(train_ds)} samples, {len(train_loader)} batches')\n",
    "print(f'Val  : {len(val_ds)} samples, {len(val_loader)} batches')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "id": "cell_model",
   "metadata": {},
   "outputs": [],
   "source": [
    "from src.models.lstm_predictor import LSTMPredictor, count_parameters\n",
    "\n",
    "model = LSTMPredictor(\n",
    "    obs_len=4, pred_len=6, input_dim=2,\n",
    "    hidden_dim=128, num_layers=2, dropout=0.1,\n",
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
    "from src.training.trainer import Trainer\n",
    "\n",
    "trainer = Trainer(\n",
    "    model          = model,\n",
    "    train_loader   = train_loader,\n",
    "    val_loader     = val_loader,\n",
    "    lr             = 1e-3,\n",
    "    weight_decay   = 1e-4,\n",
    "    checkpoint_dir = os.path.join(PROJECT_ROOT, 'experiments', 'baseline_lstm'),\n",
    ")\n",
    "\n",
    "history = trainer.train(n_epochs=50, print_every=5)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "id": "cell_curves",
   "metadata": {},
   "outputs": [],
   "source": [
    "epochs = range(1, len(history['train_loss']) + 1)\n",
    "fig, axes = plt.subplots(1, 3, figsize=(15, 4))\n",
    "\n",
    "axes[0].plot(epochs, history['train_loss'], label='Train', color='steelblue')\n",
    "axes[0].plot(epochs, history['val_loss'],   label='Val',   color='tomato')\n",
    "axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('MSE Loss')\n",
    "axes[0].set_title('Loss'); axes[0].legend(); axes[0].grid(True, alpha=0.3)\n",
    "\n",
    "axes[1].plot(epochs, history['val_ade'], color='seagreen')\n",
    "axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('ADE (m)')\n",
    "axes[1].set_title('Validation ADE (lower is better)'); axes[1].grid(True, alpha=0.3)\n",
    "\n",
    "axes[2].plot(epochs, history['val_fde'], color='darkorange')\n",
    "axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('FDE (m)')\n",
    "axes[2].set_title('Validation FDE (lower is better)'); axes[2].grid(True, alpha=0.3)\n",
    "\n",
    "plt.suptitle('Baseline LSTM — Training Curves', fontsize=13)\n",
    "plt.tight_layout()\n",
    "save_path = os.path.join(os.getcwd(), 'baseline_training_curves.png')\n",
    "plt.savefig(save_path, dpi=150, bbox_inches='tight')\n",
    "print(f'✅ Saved: {save_path}')\n",
    "print(f'Best val ADE: {min(history[\"val_ade\"]):.4f}m')\n",
    "print(f'Best val FDE: {min(history[\"val_fde\"]):.4f}m')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "id": "cell_preds",
   "metadata": {},
   "outputs": [],
   "source": [
    "from src.training.trainer import compute_ade, compute_fde\n",
    "\n",
    "trainer.load_best_checkpoint()\n",
    "model.eval()\n",
    "device = next(model.parameters()).device\n",
    "\n",
    "val_batch = next(iter(val_loader))\n",
    "hist = val_batch['target_hist'].to(device)\n",
    "fut  = val_batch['target_fut'].to(device)\n",
    "\n",
    "with torch.no_grad():\n",
    "    pred = model(hist)\n",
    "\n",
    "hist_np = hist.cpu().numpy()\n",
    "fut_np  = fut.cpu().numpy()\n",
    "pred_np = pred.cpu().numpy()\n",
    "\n",
    "print(f'Batch ADE: {compute_ade(pred, fut):.4f}m')\n",
    "print(f'Batch FDE: {compute_fde(pred, fut):.4f}m')\n",
    "\n",
    "fig, axes = plt.subplots(2, 3, figsize=(15, 10))\n",
    "axes = axes.flatten()\n",
    "\n",
    "for i, ax in enumerate(axes):\n",
    "    ax.plot(hist_np[i, :, 0], hist_np[i, :, 1],\n",
    "            'o-', color='steelblue', lw=2, ms=5, label='History')\n",
    "    ax.plot(fut_np[i, :, 0], fut_np[i, :, 1],\n",
    "            's--', color='tomato', lw=2, ms=5, label='GT future')\n",
    "    ax.plot(pred_np[i, :, 0], pred_np[i, :, 1],\n",
    "            'd--', color='seagreen', lw=2, ms=5, label='Predicted')\n",
    "    ax.scatter([0], [0], color='black', s=80, zorder=5)\n",
    "    sample_ade = float(np.mean(np.sqrt(np.sum((pred_np[i] - fut_np[i])**2, axis=-1))))\n",
    "    ax.set_title(f'Sample {i}  |  ADE: {sample_ade:.2f}m', fontsize=10)\n",
    "    ax.set_xlabel('x (m)', fontsize=9); ax.set_ylabel('y (m)', fontsize=9)\n",
    "    ax.legend(fontsize=7); ax.grid(True, alpha=0.3); ax.set_aspect('equal')\n",
    "\n",
    "plt.suptitle('Baseline LSTM — Predictions vs Ground Truth', fontsize=12)\n",
    "plt.tight_layout()\n",
    "save_path = os.path.join(os.getcwd(), 'baseline_predictions.png')\n",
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

with open("notebooks/03_train_baseline.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print("✅ notebooks/03_train_baseline.ipynb")
PYEOF

echo ""
echo "======================================="
echo "✅ Phase 2 setup complete! Files created:"
echo "   src/models/lstm_predictor.py"
echo "   src/training/trainer.py"
echo "   notebooks/03_train_baseline.ipynb"
echo "   experiments/baseline_lstm/  (empty, ready for checkpoints)"
echo ""
echo "Next: open notebooks/03_train_baseline.ipynb in VS Code and run all cells"
echo "======================================="
