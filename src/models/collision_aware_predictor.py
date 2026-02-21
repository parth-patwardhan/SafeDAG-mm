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
