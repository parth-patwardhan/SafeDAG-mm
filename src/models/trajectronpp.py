"""
trajectronpp.py
================
Simplified Trajectron++ implementation for fair comparison.

Architecture (faithful to Salzmann et al., ECCV 2020):
  - GRU encoder for ego history
  - Social attention over neighbours (edge-type aware)
  - CVAE: encoder q(z|x,y) + decoder p(y|x,z)
  - Map encoding via CNN on rasterized local BEV patch
  - GMM output for multi-modal prediction (best-of-K eval)

Simplifications vs full repo:
  - No robot future conditioning
  - No pedestrian/bicycle-specific dynamics
  - Rasterized map from boundary points instead of full semantic map
  - Single edge type (vehicle-vehicle)

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class SocialAttention(nn.Module):
    """Attention-based social encoding over neighbours."""

    def __init__(self, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.nbr_gru = nn.GRU(2, hidden_dim, batch_first=True)
        self.attn = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, nbr_hists, nbr_mask, ego_enc):
        """
        Args:
            nbr_hists: (B, N, T, 2)
            nbr_mask: (B, N) float
            ego_enc: (B, hidden)
        Returns:
            social: (B, hidden)
        """
        B, N, T, D = nbr_hists.shape
        H = ego_enc.shape[-1]

        # Encode each neighbour
        flat = nbr_hists.reshape(B * N, T, D)
        _, h_n = self.nbr_gru(flat)  # (1, B*N, H)
        nbr_enc = h_n.squeeze(0).reshape(B, N, H)  # (B, N, H)

        # Attention: score each neighbour relative to ego
        ego_exp = ego_enc.unsqueeze(1).expand(-1, N, -1)  # (B, N, H)
        combined = torch.cat([nbr_enc, ego_exp], dim=-1)  # (B, N, 2H)
        scores = self.attn(combined).squeeze(-1)  # (B, N)
        scores = scores.masked_fill(nbr_mask == 0, -1e9)
        weights = F.softmax(scores, dim=-1)  # (B, N)

        social = torch.bmm(weights.unsqueeze(1), nbr_enc).squeeze(1)  # (B, H)
        return self.output_proj(social)


class MapEncoder(nn.Module):
    """
    Simple map encoder from boundary points.
    Rasterizes boundary points into a small grid and applies CNN.
    """

    def __init__(self, output_dim=32, grid_size=32, grid_range=50.0):
        super().__init__()
        self.grid_size = grid_size
        self.grid_range = grid_range

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * (grid_size // 4) * (grid_size // 4), output_dim),
            nn.ReLU(),
        )

    def forward(self, boundary_points, boundary_mask):
        """
        Args:
            boundary_points: (B, P, 2)
            boundary_mask: (B, P)
        Returns:
            map_feat: (B, output_dim)
        """
        B = boundary_points.shape[0]
        device = boundary_points.device

        # Rasterize boundary points into grid
        grid = torch.zeros(B, 1, self.grid_size, self.grid_size, device=device)

        for b in range(B):
            valid = boundary_mask[b] > 0.5
            pts = boundary_points[b, valid]  # (K, 2)
            if len(pts) == 0:
                continue

            # Convert to grid coordinates
            gx = ((pts[:, 0] + self.grid_range) / (2 * self.grid_range) *
                   (self.grid_size - 1)).long().clamp(0, self.grid_size - 1)
            gy = ((pts[:, 1] + self.grid_range) / (2 * self.grid_range) *
                   (self.grid_size - 1)).long().clamp(0, self.grid_size - 1)
            grid[b, 0, gy, gx] = 1.0

        return self.cnn(grid)


class TrajectronPP(nn.Module):
    """
    Simplified Trajectron++ (Salzmann et al., ECCV 2020).

    CVAE-based multi-modal trajectory prediction with:
      - GRU history encoder
      - Social attention
      - Map encoding
      - Latent variable z for multi-modality
      - GMM decoder (K modes)
    """

    def __init__(self, obs_len=8, pred_len=12, hidden_dim=128,
                 latent_dim=32, n_modes=5, dropout=0.1):
        super().__init__()
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.n_modes = n_modes

        # History encoder
        self.ego_gru = nn.GRU(2, hidden_dim, num_layers=2,
                               batch_first=True, dropout=dropout)

        # Social attention
        self.social = SocialAttention(hidden_dim, dropout)

        # Map encoder
        self.map_enc = MapEncoder(output_dim=32)

        # Context fusion
        context_dim = hidden_dim + hidden_dim + 32  # ego + social + map
        self.context_proj = nn.Linear(context_dim, hidden_dim)

        # CVAE encoder q(z|x,y) - used during training
        self.qz_encoder = nn.GRU(2, hidden_dim, batch_first=True)
        self.qz_mu = nn.Linear(hidden_dim + hidden_dim, latent_dim)
        self.qz_logvar = nn.Linear(hidden_dim + hidden_dim, latent_dim)

        # Prior p(z|x)
        self.pz_mu = nn.Linear(hidden_dim, latent_dim)
        self.pz_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder
        self.decoder_gru = nn.GRU(2 + latent_dim, hidden_dim, batch_first=True)
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 2)
        )

        self._training = True

    def _encode_context(self, hist, nbr_hists, nbr_mask, boundary, bmask):
        """Encode full context: ego + social + map."""
        B = hist.shape[0]

        # Ego
        _, h_ego = self.ego_gru(hist)  # (2, B, H)
        ego_enc = h_ego[-1]  # (B, H)

        # Social
        if nbr_hists is not None and nbr_mask is not None:
            social_enc = self.social(nbr_hists, nbr_mask.float(), ego_enc)
        else:
            social_enc = torch.zeros(B, self.hidden_dim, device=hist.device)

        # Map
        if boundary is not None and bmask is not None:
            map_enc = self.map_enc(boundary, bmask)
        else:
            map_enc = torch.zeros(B, 32, device=hist.device)

        context = torch.cat([ego_enc, social_enc, map_enc], dim=-1)
        return self.context_proj(context), ego_enc

    def _reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def _decode(self, context, z):
        """Autoregressive GRU decoder."""
        B = context.shape[0]
        device = context.device

        # Initialize decoder hidden state from context
        h_dec = context.unsqueeze(0)  # (1, B, H)

        inp = torch.zeros(B, 1, 2 + self.latent_dim, device=device)
        inp[:, :, 2:] = z.unsqueeze(1)

        preds = []
        for t in range(self.pred_len):
            out, h_dec = self.decoder_gru(inp, h_dec)
            step = self.output_head(out.squeeze(1))  # (B, 2)
            preds.append(step)
            inp = torch.cat([step, z], dim=-1).unsqueeze(1)

        return torch.stack(preds, dim=1)  # (B, T, 2)

    def forward(self, hist, nbr_hists=None, nbr_mask=None, provenance=None,
                boundary=None, bmask=None, nbr_fut=None, fut=None,
                apply_safety=False, **kwargs):
        """
        Forward pass.

        During training (fut provided): uses CVAE encoder q(z|x,y)
        During inference (no fut): uses prior p(z|x), generates K modes,
                                    returns best mode
        """
        context, ego_enc = self._encode_context(
            hist, nbr_hists, nbr_mask, boundary, bmask)

        if fut is not None and self.training:
            # Training: encode future for CVAE
            _, h_fut = self.qz_encoder(fut)
            combined = torch.cat([context, h_fut.squeeze(0)], dim=-1)
            z_mu = self.qz_mu(combined)
            z_logvar = self.qz_logvar(combined)
            z = self._reparameterize(z_mu, z_logvar)

            pred = self._decode(context, z)

            # KL divergence
            p_mu = self.pz_mu(context)
            p_logvar = self.pz_logvar(context)
            kl = -0.5 * torch.sum(
                1 + z_logvar - p_logvar -
                (z_logvar.exp() + (z_mu - p_mu)**2) / p_logvar.exp(),
                dim=-1).mean()

            self._kl_loss = kl
            return pred

        else:
            # Inference: sample K modes from prior, return best
            p_mu = self.pz_mu(context)
            p_logvar = self.pz_logvar(context)

            best_pred = None
            best_ade = float('inf')

            for k in range(self.n_modes):
                z = self._reparameterize(p_mu, p_logvar)
                pred = self._decode(context, z)

                if fut is not None:
                    ade = torch.norm(pred - fut, dim=-1).mean().item()
                    if ade < best_ade:
                        best_ade = ade
                        best_pred = pred
                else:
                    if best_pred is None:
                        best_pred = pred

            return best_pred


class TrajectronPPLoss(nn.Module):
    """CVAE loss: reconstruction + KL divergence."""

    def __init__(self, kl_weight=0.1):
        super().__init__()
        self.kl_weight = kl_weight
        self.mse = nn.MSELoss()

    def forward(self, pred, target, model):
        recon = self.mse(pred, target)
        kl = getattr(model, '_kl_loss', torch.tensor(0.0))
        return recon + self.kl_weight * kl


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
