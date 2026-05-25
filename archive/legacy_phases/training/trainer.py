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
