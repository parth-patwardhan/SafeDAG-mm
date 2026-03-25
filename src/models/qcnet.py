"""
qcnet.py
=========
Simplified QCNet implementation for fair comparison.

Architecture (faithful to Zhou et al., CVPR 2023):
  - Query-centric relative encoding (each agent in its own frame)
  - Transformer encoder for agent history
  - Attention-based social aggregation over neighbours
  - Map encoding with attention pooling
  - Multi-modal MLP decoder (K modes, winner-takes-all loss)

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class QCNet(nn.Module):
    def __init__(self, obs_len=8, pred_len=12, d_model=128, n_heads=4,
                 n_layers=3, n_modes=6, dropout=0.1):
        super().__init__()
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.d_model = d_model
        self.n_modes = n_modes

        # Ego history encoder (GRU + transformer layers)
        self.ego_pos = nn.Sequential(
            nn.Linear(2, d_model), nn.LayerNorm(d_model), nn.ReLU())
        self.temporal_enc = nn.Embedding(obs_len, d_model)
        self.ego_self_attn = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, n_heads, d_model * 2,
                                        dropout=dropout, batch_first=True,
                                        norm_first=True)
            for _ in range(n_layers)
        ])

        # Neighbour encoder
        self.nbr_gru = nn.GRU(2, d_model, num_layers=2, batch_first=True,
                               dropout=dropout)
        self.nbr_norm = nn.LayerNorm(d_model)

        # Social attention (ego-relative scoring)
        self.social_score = nn.Sequential(
            nn.Linear(2 * d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
        self.social_proj = nn.Linear(d_model, d_model)

        # Map encoder
        self.map_enc = nn.Sequential(
            nn.Linear(2, 64), nn.ReLU(),
            nn.Linear(64, d_model), nn.LayerNorm(d_model))
        self.map_score = nn.Linear(d_model, 1)
        self.map_proj = nn.Linear(d_model, d_model)

        # Context fusion
        self.fusion = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.LayerNorm(d_model), nn.ReLU())

        # Multi-modal decoder heads
        self.mode_emb = nn.Parameter(torch.randn(n_modes, d_model) * 0.02)
        self.decoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * d_model, d_model), nn.ReLU(),
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model), nn.ReLU(),
                nn.Linear(d_model, pred_len * 2))
            for _ in range(n_modes)
        ])
        self.mode_cls = nn.Sequential(
            nn.Linear(2 * d_model, d_model // 2), nn.ReLU(),
            nn.Linear(d_model // 2, 1))

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GRU):
                for name, p in m.named_parameters():
                    if 'weight' in name:
                        nn.init.orthogonal_(p, gain=0.5)
                    elif 'bias' in name:
                        nn.init.zeros_(p)

    def forward(self, hist, nbr_hists=None, nbr_mask=None, provenance=None,
                boundary=None, bmask=None, nbr_fut=None, fut=None,
                apply_safety=False, **kwargs):
        B = hist.shape[0]
        device = hist.device

        # ── Ego encoding ──────────────────────────────────────────────
        pos = self.ego_pos(hist)  # (B, T, d)
        t_idx = torch.arange(self.obs_len, device=device)
        x = pos + self.temporal_enc(t_idx).unsqueeze(0)
        for layer in self.ego_self_attn:
            x = layer(x)
        ego_enc = x[:, -1, :]  # (B, d)

        # ── Neighbour encoding ────────────────────────────────────────
        if nbr_hists is not None and nbr_mask is not None:
            B2, N, T, D = nbr_hists.shape
            _, h_n = self.nbr_gru(nbr_hists.reshape(B2 * N, T, D))
            ne = self.nbr_norm(h_n[-1].reshape(B, N, self.d_model))
            ne = ne * nbr_mask.unsqueeze(-1).float()

            # Attention pooling
            ego_r = ego_enc.unsqueeze(1).expand(-1, N, -1)
            sc = self.social_score(torch.cat([ne, ego_r], -1)).squeeze(-1)
            sc = sc.masked_fill(nbr_mask == 0, -1e9)
            w = F.softmax(sc, dim=-1)
            social = self.social_proj(torch.bmm(w.unsqueeze(1), ne).squeeze(1))
        else:
            social = torch.zeros(B, self.d_model, device=device)

        # ── Map encoding ──────────────────────────────────────────────
        if boundary is not None and bmask is not None:
            mt = self.map_enc(boundary)
            ms = self.map_score(mt).squeeze(-1)
            ms = ms.masked_fill(bmask == 0, -1e9)
            mw = F.softmax(ms, dim=-1)
            map_ctx = self.map_proj(torch.bmm(mw.unsqueeze(1), mt).squeeze(1))
        else:
            map_ctx = torch.zeros(B, self.d_model, device=device)

        # ── Fusion + decode ───────────────────────────────────────────
        ctx = self.fusion(torch.cat([ego_enc, social, map_ctx], -1))

        modes_q = self.mode_emb.unsqueeze(0).expand(B, -1, -1)
        ctx_exp = ctx.unsqueeze(1).expand(-1, self.n_modes, -1)
        cat = torch.cat([modes_q, ctx_exp], -1)  # (B, K, 2d)

        preds = []
        for k in range(self.n_modes):
            p = self.decoders[k](cat[:, k, :]).reshape(B, self.pred_len, 2)
            preds.append(p)
        preds = torch.stack(preds, 1)  # (B, K, T, 2)

        probs = self.mode_cls(cat).squeeze(-1)  # (B, K)
        probs = F.softmax(probs, dim=-1)

        if self.training and fut is not None:
            fut_exp = fut.unsqueeze(1).expand(-1, self.n_modes, -1, -1)
            ade_per_mode = torch.norm(preds - fut_exp, dim=-1).mean(-1)  # (B, K)
            best = ade_per_mode.argmin(1)  # (B,)
            self._mode_probs = probs
            self._best_mode = best
            return preds[torch.arange(B, device=device), best]
        else:
            return preds[torch.arange(B, device=device), probs.argmax(1)]


class QCNetLoss(nn.Module):
    def __init__(self, cls_weight=0.5):
        super().__init__()
        self.cls_weight = cls_weight

    def forward(self, pred, target, model):
        reg = F.mse_loss(pred, target)
        if hasattr(model, '_mode_probs') and hasattr(model, '_best_mode'):
            cls = F.cross_entropy(model._mode_probs, model._best_mode)
        else:
            cls = torch.tensor(0.0, device=pred.device)
        return reg + self.cls_weight * cls


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)