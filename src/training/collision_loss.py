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
