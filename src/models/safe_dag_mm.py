"""
safe_dag_mm.py
===============
SafeDAG-MM: Multi-Modal Safety-Aware Dynamic Agent Graph LSTM.

Extension of SafeDAG-LSTM (Patwardhan, 2026) that produces K=6 candidate
trajectories per scene, each with an associated confidence score.

Key differences from SafeDAG-LSTM:
  - K learned mode embeddings condition the decoder initial state
  - Decoder is called K times (shared weights), producing (B, K, T, 2)
  - Mode confidence head outputs (B, K) logits
  - Loss = GMM NLL + Winner-Takes-All MSE + diversity + safety auxiliaries

At inference, the K candidates are passed through the safety pipeline
(OBB hard projection + kinematic smoother) and the most feasible
collision-free mode is selected.

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ════════════════════════════════════════════════════════════════════════
# Re-use the well-tested sub-modules from safe_dag_lstm.py
# ════════════════════════════════════════════════════════════════════════

class GraphAttentionLayer(nn.Module):
    """Identical to SafeDAG-LSTM v1 implementation."""
    def __init__(self, in_dim, out_dim, dropout=0.1):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a = nn.Linear(2 * out_dim, 1, bias=False)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, node_features, mask=None):
        B, N, _ = node_features.shape
        h = self.W(node_features)
        h_i = h.unsqueeze(2).expand(-1, -1, N, -1)
        h_j = h.unsqueeze(1).expand(-1, N, -1, -1)
        e = self.leaky_relu(self.a(torch.cat([h_i, h_j], dim=-1)).squeeze(-1))
        if mask is not None:
            mask_2d = mask.unsqueeze(1) * mask.unsqueeze(2)
            e = e.masked_fill(mask_2d == 0, -1e9)
        alpha = F.softmax(e, dim=-1)
        alpha = self.dropout(alpha)
        return torch.bmm(alpha, h)


class MultiHeadGAT(nn.Module):
    def __init__(self, in_dim, out_dim, n_heads=4, dropout=0.1):
        super().__init__()
        assert out_dim % n_heads == 0
        head_dim = out_dim // n_heads
        self.heads = nn.ModuleList([
            GraphAttentionLayer(in_dim, head_dim, dropout) for _ in range(n_heads)
        ])
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x, mask=None):
        head_outs = [head(x, mask) for head in self.heads]
        return self.norm(torch.cat(head_outs, dim=-1))


class RoadBoundaryEncoder(nn.Module):
    def __init__(self, point_dim=2, hidden_dim=64, output_dim=64):
        super().__init__()
        self.point_encoder = nn.Sequential(
            nn.Linear(point_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.attn_query = nn.Linear(hidden_dim, 1)
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        self.output_dim = output_dim

    def forward(self, boundary_points, boundary_mask=None):
        h = self.point_encoder(boundary_points)
        scores = self.attn_query(h).squeeze(-1)
        if boundary_mask is not None:
            scores = scores.masked_fill(boundary_mask == 0, -1e9)
        weights = F.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), h).squeeze(1)
        return self.output_proj(context)


# ════════════════════════════════════════════════════════════════════════
# SafeDAG-MM
# ════════════════════════════════════════════════════════════════════════

class SafeDAGMM(nn.Module):
    """Multi-modal SafeDAG.

    Produces K=6 candidate trajectories and corresponding mode confidences.

    Architecture:
        ego, nbr_hists -> encoders -> shared scene encoding
        scene_encoding + K mode embeddings -> K decoder initial states
        decoder (shared, called K times) -> K trajectories
        scene_encoding -> confidence MLP -> K logits

    All sub-modules (GAT, road encoder, provenance gating) reuse the
    v1 SafeDAG-LSTM design verbatim — only the decoder loop is new.
    """

    def __init__(self,
                 obs_len: int = 8,
                 pred_len: int = 12,
                 input_dim: int = 2,
                 hidden_dim: int = 128,
                 num_layers: int = 2,
                 dropout: float = 0.1,
                 provenance_dim: int = 32,
                 road_hidden: int = 64,
                 road_output: int = 64,
                 n_gat_heads: int = 4,
                 num_modes: int = 6):
        super().__init__()
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_modes = num_modes

        # ── Encoders (identical to v1) ─────────────────────────────────
        self.ego_encoder = nn.LSTM(
            input_dim, hidden_dim, num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0)
        self.nbr_encoder = nn.LSTM(
            input_dim, hidden_dim, num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0)

        self.provenance_embed = nn.Embedding(2, provenance_dim)
        self.prov_gate = nn.Sequential(
            nn.Linear(hidden_dim + provenance_dim, hidden_dim), nn.Sigmoid())
        self.prov_proj = nn.Sequential(
            nn.Linear(hidden_dim + provenance_dim, hidden_dim), nn.ReLU())

        self.social_gat = MultiHeadGAT(
            hidden_dim, hidden_dim, n_heads=n_gat_heads, dropout=dropout)
        self.social_attn = nn.Linear(hidden_dim, 1)

        self.road_encoder = RoadBoundaryEncoder(
            point_dim=input_dim, hidden_dim=road_hidden, output_dim=road_output)

        # Scene encoding dim (ego + social + road)
        self.scene_dim = hidden_dim + hidden_dim + road_output

        # ── Mode embeddings (K learned vectors) ────────────────────────
        # Each mode adds a learned offset to the scene encoding before
        # the decoder is initialised.
        self.mode_embed = nn.Parameter(
            torch.randn(num_modes, hidden_dim) * 0.02)

        # ── Fusion: produces decoder initial (h, c) for each mode ──────
        # Input: scene + mode embedding
        fusion_in = self.scene_dim + hidden_dim
        self.fusion_h = nn.Sequential(
            nn.Linear(fusion_in, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim))
        self.fusion_c = nn.Sequential(
            nn.Linear(fusion_in, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim))

        # ── Shared decoder (called K times) ────────────────────────────
        self.decoder = nn.LSTM(
            input_dim + road_output, hidden_dim, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
            nn.Linear(hidden_dim // 2, input_dim))

        # ── Confidence head ────────────────────────────────────────────
        # Takes scene_encoding + K mode embeddings -> K logits
        self.confidence_head = nn.Sequential(
            nn.Linear(self.scene_dim + hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1))

    # ── helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _displacement(positions):
        zeros = torch.zeros(*positions.shape[:-2], 1, positions.shape[-1],
                            device=positions.device, dtype=positions.dtype)
        cat = torch.cat([zeros, positions], dim=-2)
        return cat[..., 1:, :] - cat[..., :-1, :]

    def _encode_ego(self, hist):
        disp = self._displacement(hist)
        _, (h, c) = self.ego_encoder(disp)
        return h, c

    def _encode_neighbours(self, nbr_hists, nbr_mask_float, provenance=None):
        B, N, T, F_ = nbr_hists.shape
        disp = self._displacement(nbr_hists).reshape(B * N, T, F_)
        _, (h_n, _) = self.nbr_encoder(disp)
        nbr_enc = h_n[-1].reshape(B, N, self.hidden_dim)

        if provenance is not None:
            prov_emb = self.provenance_embed(provenance)
            combined = torch.cat([nbr_enc, prov_emb], dim=-1)
            gate = self.prov_gate(combined)
            proj = self.prov_proj(combined)
            nbr_enc = gate * nbr_enc + (1 - gate) * proj

        return nbr_enc * nbr_mask_float.unsqueeze(-1)

    def _social_context(self, nbr_enc, nbr_mask_float):
        social_out = self.social_gat(nbr_enc, nbr_mask_float)
        scores = self.social_attn(social_out).squeeze(-1)
        scores = scores.masked_fill(nbr_mask_float == 0, -1e9)
        weights = F.softmax(scores, dim=-1)
        return torch.bmm(weights.unsqueeze(1), social_out).squeeze(1)

    # ── forward ────────────────────────────────────────────────────────

    def forward(self, hist, nbr_hists=None, nbr_mask=None, provenance=None,
                boundary_points=None, boundary_mask=None,
                nbr_fut=None, apply_safety=False):
        """
        Returns:
            preds:        (B, K, T, 2)
            mode_logits:  (B, K)
        """
        B = hist.shape[0]
        device = hist.device
        K = self.num_modes

        # 1. Ego encoding
        h_ego, c_ego = self._encode_ego(hist)         # (L, B, H)
        ego_top = h_ego[-1]                            # (B, H)

        # 2. Social context
        if nbr_hists is not None and nbr_mask is not None:
            mask_float = nbr_mask.float() if nbr_mask.dtype == torch.bool else nbr_mask
            nbr_enc = self._encode_neighbours(nbr_hists, mask_float, provenance)
            social = self._social_context(nbr_enc, mask_float)
        else:
            social = torch.zeros(B, self.hidden_dim, device=device)

        # 3. Road context
        if boundary_points is not None:
            road = self.road_encoder(boundary_points, boundary_mask)
        else:
            road = torch.zeros(B, self.road_encoder.output_dim, device=device)

        scene = torch.cat([ego_top, social, road], dim=-1)   # (B, scene_dim)

        # 4. K decoder initial states (mode-conditioned)
        # scene_expanded: (B, K, scene_dim); mode_emb_expanded: (B, K, H)
        scene_exp = scene.unsqueeze(1).expand(B, K, self.scene_dim)
        mode_exp  = self.mode_embed.unsqueeze(0).expand(B, K, self.hidden_dim)
        fusion_in = torch.cat([scene_exp, mode_exp], dim=-1)  # (B, K, scene_dim+H)

        fh = self.fusion_h(fusion_in.reshape(B * K, -1)).reshape(B, K, self.hidden_dim)
        fc = self.fusion_c(fusion_in.reshape(B * K, -1)).reshape(B, K, self.hidden_dim)

        # 5. Confidence logits (computed from scene+mode pre-decoding)
        mode_logits = self.confidence_head(
            fusion_in.reshape(B * K, -1)).reshape(B, K)

        # 6. Decode K trajectories in one batched call (flatten K into batch)
        # h_ego: (L, B, H) - replicate per mode, then overwrite top layer with fh.
        # Final shape needed: (L, B*K, H).
        h_init = h_ego.unsqueeze(2).expand(-1, -1, K, -1).clone()  # (L, B, K, H)
        c_init = c_ego.unsqueeze(2).expand(-1, -1, K, -1).clone()  # (L, B, K, H)
        h_init[-1] = fh                                            # fh is (B, K, H)
        c_init[-1] = fc

        h_dec = h_init.reshape(self.num_layers, B * K, self.hidden_dim).contiguous()
        c_dec = c_init.reshape(self.num_layers, B * K, self.hidden_dim).contiguous()

        # Road context broadcast per mode
        road_per_mode = road.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)

        # Autoregressive decoding
        inp = torch.zeros(B * K, 1, self.input_dim + road_per_mode.shape[-1],
                          device=device)
        hid = (h_dec, c_dec)
        preds_BK = []
        for t in range(self.pred_len):
            out, hid = self.decoder(inp, hid)
            step_pred = self.output_head(out.squeeze(1))     # (B*K, 2)
            preds_BK.append(step_pred)
            inp = torch.cat([step_pred, road_per_mode], dim=-1).unsqueeze(1)

        preds_BK = torch.stack(preds_BK, dim=1)               # (B*K, T, 2)
        preds = preds_BK.reshape(B, K, self.pred_len, self.input_dim)

        return preds, mode_logits


# ════════════════════════════════════════════════════════════════════════
# Multi-Modal Loss: WTA-MSE + GMM-NLL + diversity + safety auxiliaries
# ════════════════════════════════════════════════════════════════════════

class SafeDAGMMLoss(nn.Module):
    """Loss for SafeDAG-MM.

    Components:
      - WTA-MSE: only the closest mode to GT is regressed (CoverNet style)
      - GMM-NLL: full Gaussian mixture negative log-likelihood (Trajectron++ style)
      - Diversity: pairwise endpoint repulsion to avoid mode collapse
      - Collision: hinge + exponential penalty on all K modes (safety constraint)
      - Road: applies if boundary provided (all K modes)
      - Smoothness: acceleration penalty on all K modes
    """

    def __init__(self,
                 lambda_wta: float = 1.0,
                 lambda_gmm: float = 0.5,
                 lambda_div: float = 0.05,
                 lambda_col: float = 0.15,
                 lambda_road: float = 0.05,
                 lambda_smooth: float = 0.05,
                 lambda_ce: float = 0.5,
                 safety_radius: float = 2.0,
                 adversarial_weight: float = 3.0,
                 gmm_sigma: float = 1.0):
        super().__init__()
        self.lambda_wta = lambda_wta
        self.lambda_gmm = lambda_gmm
        self.lambda_div = lambda_div
        self.lambda_col = lambda_col
        self.lambda_road = lambda_road
        self.lambda_smooth = lambda_smooth
        self.lambda_ce = lambda_ce
        self.safety_radius = safety_radius
        self.adv_weight = adversarial_weight
        self.gmm_sigma = gmm_sigma

    def forward(self, preds, mode_logits, target,
                nbr_fut, nbr_mask, provenance,
                boundary_points=None, boundary_mask=None):
        """
        Args:
            preds        : (B, K, T, 2)
            mode_logits  : (B, K)
            target       : (B, T, 2)
            nbr_fut      : (B, N, T, 2)
            nbr_mask     : (B, N)
            provenance   : (B, N)
            boundary_*   : (B, P, 2), (B, P)
        """
        B, K, T, _ = preds.shape
        device = preds.device

        # ── 1. Find winner mode (closest endpoint to GT) ────────────────
        endpoint_dist = torch.norm(preds[:, :, -1, :] - target[:, -1:, :].squeeze(1).unsqueeze(1), dim=-1)
        # (B, K) endpoint L2 to GT endpoint
        winner = endpoint_dist.argmin(dim=-1)     # (B,)

        # Index winner trajectory: (B, T, 2)
        winner_pred = preds[torch.arange(B, device=device), winner]

        # ── 2. WTA-MSE on winner only ───────────────────────────────────
        wta_mse = F.mse_loss(winner_pred, target)

        # ── 3. GMM-NLL across all modes ─────────────────────────────────
        # log p(target | mode) ~ Gaussian with isotropic sigma
        # Sum over time, average over batch.
        sq_err = ((preds - target.unsqueeze(1)) ** 2).sum(dim=-1)  # (B, K, T)
        log_prob_per_mode = -0.5 * sq_err.sum(dim=-1) / (self.gmm_sigma ** 2)
        # log_prob_per_mode: (B, K) — log-likelihood without normalisation const
        log_pi = F.log_softmax(mode_logits, dim=-1)                # (B, K)
        log_mix = torch.logsumexp(log_pi + log_prob_per_mode, dim=-1)
        gmm_nll = -log_mix.mean()

        # ── 4. Cross-entropy: winner index supervises mode_logits ───────
        ce_loss = F.cross_entropy(mode_logits, winner)

        # ── 5. Diversity: pairwise endpoint distance among K modes ──────
        # Penalise small pairwise distances (encourage spread).
        ep = preds[:, :, -1, :]                                    # (B, K, 2)
        pairwise = torch.cdist(ep, ep)                             # (B, K, K)
        # We want larger pairwise distances; min over off-diagonal
        eye = torch.eye(K, device=device).unsqueeze(0)
        masked = pairwise + eye * 1e6
        min_pair = masked.view(B, -1).min(dim=-1).values
        # Penalty: if min_pair < 1m, push apart
        div_loss = F.relu(1.0 - min_pair).mean()

        # ── 6. Collision (hinge + exp) on all modes ─────────────────────
        if nbr_fut is not None and nbr_mask is not None and nbr_mask.any():
            mask_float = nbr_mask.float() if nbr_mask.dtype == torch.bool else nbr_mask
            # preds: (B, K, T, 2); nbr_fut: (B, N, T, 2)
            # diff: (B, K, N, T, 2)
            diff = preds.unsqueeze(2) - nbr_fut.unsqueeze(1)
            dists = torch.norm(diff, dim=-1)                       # (B, K, N, T)
            if provenance is not None:
                w = 1.0 + provenance.float() * (self.adv_weight - 1.0)
                w = w * mask_float                                  # (B, N)
            else:
                w = mask_float                                      # (B, N)
            w = w.unsqueeze(1).unsqueeze(-1)                        # (B, 1, N, 1)
            denom = (mask_float.sum().clamp(min=1) * T * K)
            hinge = (F.relu(self.safety_radius - dists) * w).sum() / denom
            exp_term = (torch.exp(-dists / self.safety_radius) *
                        (dists < self.safety_radius).float() * w).sum() / denom
            col_loss = hinge + exp_term
        else:
            col_loss = torch.tensor(0.0, device=device)

        # ── 7. Road penalty ─────────────────────────────────────────────
        if boundary_points is not None and boundary_mask is not None:
            # preds: (B, K, T, 2); boundary: (B, P, 2)
            pred_flat = preds.reshape(B, K * T, 2)
            d = torch.cdist(pred_flat, boundary_points)             # (B, K*T, P)
            d = d + (1 - boundary_mask.float()).unsqueeze(1) * 1e9
            min_d, _ = d.min(dim=-1)                                # (B, K*T)
            road_violations = F.relu(min_d - 15.0).clamp(max=20.0)
            road_loss = road_violations.mean()
        else:
            road_loss = torch.tensor(0.0, device=device)

        # ── 8. Smoothness on all modes ──────────────────────────────────
        if T > 2:
            vel = preds[:, :, 1:] - preds[:, :, :-1]
            acc = vel[:, :, 1:] - vel[:, :, :-1]
            smooth_loss = (acc ** 2).mean()
        else:
            smooth_loss = torch.tensor(0.0, device=device)

        total = (self.lambda_wta * wta_mse
                 + self.lambda_gmm * gmm_nll
                 + self.lambda_ce * ce_loss
                 + self.lambda_div * div_loss
                 + self.lambda_col * col_loss
                 + self.lambda_road * road_loss
                 + self.lambda_smooth * smooth_loss)

        return total, {
            "wta_mse": float(wta_mse.detach()),
            "gmm_nll": float(gmm_nll.detach()),
            "ce": float(ce_loss.detach()),
            "div": float(div_loss.detach()),
            "collision": float(col_loss.detach()),
            "road": float(road_loss.detach()),
            "smooth": float(smooth_loss.detach()),
            "total": float(total.detach()),
        }


# ════════════════════════════════════════════════════════════════════════
# Builders
# ════════════════════════════════════════════════════════════════════════

def build_model(obs_len: int = 8, pred_len: int = 12,
                hidden_dim: int = 128, num_modes: int = 6,
                device: str = "cpu") -> SafeDAGMM:
    model = SafeDAGMM(
        obs_len=obs_len, pred_len=pred_len,
        hidden_dim=hidden_dim, provenance_dim=32,
        road_hidden=64, road_output=64,
        n_gat_heads=4, num_modes=num_modes,
    ).to(device)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    device = "cpu"
    model = build_model(device=device)
    print(f"SafeDAG-MM: {count_parameters(model):,} parameters")

    B, N, P, K = 4, 6, 30, 6
    hist = torch.randn(B, 8, 2)
    nbr = torch.randn(B, N, 8, 2)
    mask = torch.ones(B, N)
    prov = torch.zeros(B, N, dtype=torch.long); prov[:, -1] = 1
    boundary = torch.randn(B, P, 2)
    bmask = torch.ones(B, P)
    nbr_fut = torch.randn(B, N, 12, 2)
    target = torch.randn(B, 12, 2)

    preds, logits = model(hist, nbr, mask, prov, boundary, bmask, nbr_fut)
    print(f"preds: {tuple(preds.shape)}  logits: {tuple(logits.shape)}")
    assert preds.shape == (B, K, 12, 2)
    assert logits.shape == (B, K)

    loss_fn = SafeDAGMMLoss()
    total, parts = loss_fn(preds, logits, target, nbr_fut, mask, prov,
                           boundary, bmask)
    print(f"Loss parts: {parts}")
    total.backward()
    print("OK forward + backward pass.")
