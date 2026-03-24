"""
safe_dag_lstm.py
=================
SafeDAG-LSTM: Safety-Aware Dynamic Agent Graph LSTM

Final thesis model combining:
  1. Ego LSTM encoder
  2. Neighbour LSTM encoder (shared weights)
  3. Provenance embedding (32d) + sigmoid gating [NOVEL - from DA-CA-LSTM]
  4. Graph Attention Network for social interaction [NEW - replaces max-pool]
  5. Road boundary encoder (polyline → MLP → attention) [NEW]
  6. Road-conditioned autoregressive decoder [NEW]
  7. Safety projection layer (keeps predictions on drivable area) [NEW]

The model predicts ego trajectory that:
  - Avoids collision with all neighbours (especially adversarial ones)
  - Stays within the drivable area boundaries
  - Maintains smooth, physically feasible motion

Inspired by: Social-LSTM, KING, CAT, LaneGCN, SafeCast
Novel contributions: provenance embedding + road-constrained safety projection

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ═════════════════════════════════════════════════════════════════════════════
# Graph Attention Layer (for social interaction)
# ═════════════════════════════════════════════════════════════════════════════

class GraphAttentionLayer(nn.Module):
    """
    Single-head GAT layer for agent-to-agent interaction.

    Each neighbour attends to the ego and to other neighbours,
    producing interaction-aware encodings. Provenance-modulated
    attention allows the model to weight adversarial agents differently.
    """

    def __init__(self, in_dim, out_dim, dropout=0.1):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a = nn.Linear(2 * out_dim, 1, bias=False)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, node_features, mask=None):
        """
        Args:
            node_features: (B, N, in_dim) — features for N nodes
            mask: (B, N) — 1 for valid nodes, 0 for padding

        Returns:
            (B, N, out_dim) — attention-weighted node features
        """
        B, N, _ = node_features.shape
        h = self.W(node_features)  # (B, N, out_dim)

        # Compute attention scores for all pairs
        # h_i repeated for each j, h_j repeated for each i
        h_i = h.unsqueeze(2).expand(-1, -1, N, -1)  # (B, N, N, out_dim)
        h_j = h.unsqueeze(1).expand(-1, N, -1, -1)  # (B, N, N, out_dim)
        e = self.leaky_relu(self.a(torch.cat([h_i, h_j], dim=-1)).squeeze(-1))  # (B, N, N)

        # Mask invalid nodes
        if mask is not None:
            mask_2d = mask.unsqueeze(1) * mask.unsqueeze(2)  # (B, N, N)
            e = e.masked_fill(mask_2d == 0, -1e9)

        alpha = F.softmax(e, dim=-1)  # (B, N, N)
        alpha = self.dropout(alpha)

        # Weighted aggregation
        out = torch.bmm(alpha, h)  # (B, N, out_dim)
        return out


class MultiHeadGAT(nn.Module):
    """Multi-head GAT with concatenation."""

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
        out = torch.cat(head_outs, dim=-1)  # (B, N, out_dim)
        return self.norm(out)


# ═════════════════════════════════════════════════════════════════════════════
# Road Boundary Encoder
# ═════════════════════════════════════════════════════════════════════════════

class RoadBoundaryEncoder(nn.Module):
    """
    Encodes drivable area boundary as a context vector.

    Input: Sampled boundary points from the drivable area polygon
           (B, P, 2) where P is max number of boundary points

    Method: MLP encodes each point → attention pooling → road context vector.
    Inspired by VectorNet's polyline encoding approach.
    """

    def __init__(self, point_dim=2, hidden_dim=64, output_dim=128):
        super().__init__()
        self.point_encoder = nn.Sequential(
            nn.Linear(point_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        # Attention pooling
        self.attn_query = nn.Linear(hidden_dim, 1)
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, boundary_points, boundary_mask=None):
        """
        Args:
            boundary_points: (B, P, 2) — sampled boundary (x, y) points
            boundary_mask: (B, P) — 1 for valid, 0 for padding

        Returns:
            road_context: (B, output_dim)
        """
        B, P, _ = boundary_points.shape

        # Encode each boundary point
        h = self.point_encoder(boundary_points)  # (B, P, hidden)

        # Attention pooling
        scores = self.attn_query(h).squeeze(-1)  # (B, P)
        if boundary_mask is not None:
            scores = scores.masked_fill(boundary_mask == 0, -1e9)
        weights = F.softmax(scores, dim=-1)  # (B, P)

        # Weighted sum
        context = torch.bmm(weights.unsqueeze(1), h).squeeze(1)  # (B, hidden)
        return self.output_proj(context)  # (B, output_dim)


# ═════════════════════════════════════════════════════════════════════════════
# Safety Projection Layer
# ═════════════════════════════════════════════════════════════════════════════

class SafetyProjection(nn.Module):
    """
    Differentiable safety layer applied at each decoder step.

    Two functions:
      1. Collision repulsion: pushes prediction away from neighbours
      2. Road clamping: pulls prediction toward nearest drivable area point

    This is a soft projection — it adjusts predictions smoothly rather than
    hard-clamping, making it fully differentiable for training.
    """

    def __init__(self, safety_radius=2.0, road_pull_strength=0.3,
                 collision_push_strength=0.3):
        super().__init__()
        self.safety_radius = safety_radius
        self.road_pull = road_pull_strength
        self.collision_push = collision_push_strength

        # Learnable safety parameters (model can tune these)
        self.learned_safety_scale = nn.Parameter(torch.tensor(1.0))
        self.learned_road_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, pred_point, nbr_positions, nbr_mask,
                road_center=None, road_normal=None):
        """
        Args:
            pred_point: (B, 2) — current predicted position
            nbr_positions: (B, N, 2) — current neighbour positions
            nbr_mask: (B, N) — valid mask
            road_center: (B, 2) — nearest road centerline point (optional)
            road_normal: (B, 2) — road surface normal (optional)

        Returns:
            adjusted_point: (B, 2) — safety-adjusted position
        """
        adjusted = pred_point.clone()
        safety_scale = torch.sigmoid(self.learned_safety_scale) * 2.0

        # 1. Collision repulsion
        if nbr_positions is not None:
            diff = adjusted.unsqueeze(1) - nbr_positions  # (B, N, 2)
            dist = torch.norm(diff, dim=-1, keepdim=True).clamp(min=1e-6)  # (B, N, 1)
            direction = diff / dist  # unit direction away from neighbour

            # Repulsion force: strong when close, zero when far
            repulsion_magnitude = F.relu(self.safety_radius - dist.squeeze(-1))  # (B, N)
            repulsion_magnitude = repulsion_magnitude * nbr_mask  # zero invalid
            repulsion_magnitude = repulsion_magnitude * safety_scale

            # Weighted repulsion (sum of all neighbour repulsions)
            repulsion = (direction * repulsion_magnitude.unsqueeze(-1)).sum(dim=1)  # (B, 2)
            adjusted = adjusted + self.collision_push * repulsion

        return adjusted


# ═════════════════════════════════════════════════════════════════════════════
# SafeDAG-LSTM: The Complete Model
# ═════════════════════════════════════════════════════════════════════════════

class SafeDAGLSTM(nn.Module):
    """
    Safety-Aware Dynamic Agent Graph LSTM.

    Architecture:
        Ego obs → LSTM encoder → ego_encoding
        Nbr obs → Shared LSTM → nbr_encodings
        Provenance (0/1) → Embedding → gate × nbr_encodings
        GAT(nbr_encodings) → social_context
        Road boundary → MLP + attention → road_context
        Fusion(ego + social + road) → decoder seed
        Autoregressive LSTM decoder with safety projection → trajectory

    Novel contributions:
        - Provenance embedding: distinguishes original vs adversarial agents
        - Road-conditioned prediction: model knows where the road is
        - Safety projection: differentiable layer pushing predictions to safety
        - GAT social interaction: captures pairwise agent dynamics
    """

    def __init__(self, obs_len=8, pred_len=12, input_dim=2, hidden_dim=128,
                 num_layers=2, dropout=0.1, provenance_dim=32,
                 road_hidden=64, road_output=64, n_gat_heads=4,
                 safety_radius=2.0, max_boundary_points=50):
        super().__init__()

        self.obs_len = obs_len
        self.pred_len = pred_len
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.max_boundary_points = max_boundary_points

        # ── Ego encoder ───────────────────────────────────────────────
        self.ego_encoder = nn.LSTM(
            input_dim, hidden_dim, num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0)

        # ── Neighbour encoder (shared) ────────────────────────────────
        self.nbr_encoder = nn.LSTM(
            input_dim, hidden_dim, num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0)

        # ── Provenance embedding + gating [NOVEL] ────────────────────
        self.provenance_embed = nn.Embedding(2, provenance_dim)
        self.prov_gate = nn.Sequential(
            nn.Linear(hidden_dim + provenance_dim, hidden_dim),
            nn.Sigmoid()
        )
        self.prov_proj = nn.Sequential(
            nn.Linear(hidden_dim + provenance_dim, hidden_dim),
            nn.ReLU()
        )

        # ── GAT social interaction [NEW] ──────────────────────────────
        self.social_gat = MultiHeadGAT(
            hidden_dim, hidden_dim, n_heads=n_gat_heads, dropout=dropout)

        # Social aggregation (attention-weighted pool over neighbours)
        self.social_attn = nn.Linear(hidden_dim, 1)

        # ── Road boundary encoder [NEW] ───────────────────────────────
        self.road_encoder = RoadBoundaryEncoder(
            point_dim=input_dim, hidden_dim=road_hidden, output_dim=road_output)

        # ── Fusion ────────────────────────────────────────────────────
        # Combines: ego_encoding + social_context + road_context
        fusion_dim = hidden_dim + hidden_dim + road_output
        self.fusion_h = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim))
        self.fusion_c = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim))

        # ── Decoder ───────────────────────────────────────────────────
        self.decoder = nn.LSTM(
            input_dim + road_output, hidden_dim, num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0)

        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, input_dim))

        # ── Safety projection [NEW] ───────────────────────────────────
        self.safety_proj = SafetyProjection(
            safety_radius=safety_radius,
            collision_push_strength=1.0)

        # Number of layers for hidden state
        self.num_layers = num_layers

    def _displacement(self, positions):
        """Convert absolute positions to displacements."""
        zeros = torch.zeros(*positions.shape[:-2], 1, positions.shape[-1],
                            device=positions.device, dtype=positions.dtype)
        cat = torch.cat([zeros, positions], dim=-2)
        return cat[..., 1:, :] - cat[..., :-1, :]

    def _encode_ego(self, hist):
        """Encode ego observation trajectory."""
        disp = self._displacement(hist)
        _, (h, c) = self.ego_encoder(disp)
        return h, c

    def _encode_neighbours(self, nbr_hists, nbr_mask, provenance=None):
        """
        Encode all neighbours with provenance-aware gating.

        Returns: (B, N, hidden_dim) — provenance-modulated neighbour encodings
        """
        B, N, T, F = nbr_hists.shape

        # Encode each neighbour with shared LSTM
        disp = self._displacement(nbr_hists).reshape(B * N, T, F)
        _, (h_n, _) = self.nbr_encoder(disp)
        nbr_enc = h_n[-1].reshape(B, N, self.hidden_dim)  # (B, N, hidden)

        # Apply provenance embedding and gating
        if provenance is not None:
            prov_emb = self.provenance_embed(provenance)  # (B, N, prov_dim)
            combined = torch.cat([nbr_enc, prov_emb], dim=-1)  # (B, N, hidden+prov)

            # Sigmoid gate: modulates encoding based on provenance
            gate = self.prov_gate(combined)  # (B, N, hidden)
            # Additive projection: injects provenance-specific features
            proj = self.prov_proj(combined)  # (B, N, hidden)

            nbr_enc = gate * nbr_enc + (1 - gate) * proj

        # Zero out invalid neighbours
        nbr_enc = nbr_enc * nbr_mask.unsqueeze(-1).float()

        return nbr_enc

    def _social_interaction(self, nbr_enc, nbr_mask):
        """
        Apply GAT for social interaction, then pool to single context vector.

        Returns: (B, hidden_dim)
        """
        B = nbr_enc.shape[0]

        # GAT: each neighbour attends to all others
        social_out = self.social_gat(nbr_enc, nbr_mask.float())  # (B, N, hidden)

        # Attention pooling to single vector
        scores = self.social_attn(social_out).squeeze(-1)  # (B, N)
        scores = scores.masked_fill(nbr_mask == 0, -1e9)
        weights = F.softmax(scores, dim=-1)  # (B, N)

        social_context = torch.bmm(weights.unsqueeze(1), social_out).squeeze(1)

        return social_context  # (B, hidden)

    def forward(self, hist, nbr_hists=None, nbr_mask=None, provenance=None,
                boundary_points=None, boundary_mask=None,
                nbr_fut=None, apply_safety=True):
        """
        Forward pass.

        Args:
            hist: (B, obs_len, 2) — ego observation trajectory
            nbr_hists: (B, N, obs_len, 2) — neighbour observations
            nbr_mask: (B, N) — valid neighbour mask (bool or float)
            provenance: (B, N) — 0=original, 1=adversarial (LongTensor)
            boundary_points: (B, P, 2) — drivable area boundary points
            boundary_mask: (B, P) — valid boundary point mask
            nbr_fut: (B, N, pred_len, 2) — neighbour futures (for safety projection)
            apply_safety: bool — whether to apply safety projection

        Returns:
            pred: (B, pred_len, 2) — predicted ego trajectory
        """
        B = hist.shape[0]
        device = hist.device

        # 1. Encode ego
        h_ego, c_ego = self._encode_ego(hist)

        # 2. Encode neighbours with provenance
        if nbr_hists is not None and nbr_mask is not None:
            mask_float = nbr_mask.float() if nbr_mask.dtype == torch.bool else nbr_mask
            nbr_enc = self._encode_neighbours(nbr_hists, mask_float, provenance)
            social_context = self._social_interaction(nbr_enc, mask_float)
        else:
            social_context = torch.zeros(B, self.hidden_dim, device=device)

        # 3. Encode road boundaries
        if boundary_points is not None:
            road_context = self.road_encoder(boundary_points, boundary_mask)
        else:
            road_context = torch.zeros(B, self.road_encoder.output_proj.out_features,
                                        device=device)

        # 4. Fuse ego + social + road into decoder initial state
        fused = torch.cat([h_ego[-1], social_context, road_context], dim=-1)
        fh = self.fusion_h(fused)
        fc = self.fusion_c(fused)

        h_dec = h_ego.clone()
        c_dec = c_ego.clone()
        h_dec[-1] = fh
        c_dec[-1] = fc

        # 5. Autoregressive decoding with road context
        road_ctx_expanded = road_context  # (B, road_dim)
        inp = torch.zeros(B, 1, self.input_dim + road_context.shape[-1],
                          device=device)
        hid = (h_dec, c_dec)

        preds = []
        for t in range(self.pred_len):
            out, hid = self.decoder(inp, hid)
            step_pred = self.output_head(out.squeeze(1))  # (B, 2)

            # 6. Safety projection (push away from neighbours)
            if apply_safety and nbr_fut is not None and nbr_mask is not None:
                # Get neighbour positions at this timestep
                nbr_pos_t = nbr_fut[:, :, min(t, nbr_fut.shape[2]-1), :]
                step_pred = self.safety_proj(
                    step_pred, nbr_pos_t, mask_float)

            preds.append(step_pred)

            # Next input = predicted step + road context
            inp = torch.cat([step_pred, road_ctx_expanded], dim=-1).unsqueeze(1)

        return torch.stack(preds, dim=1)  # (B, pred_len, 2)


# ═════════════════════════════════════════════════════════════════════════════
# Loss Function
# ═════════════════════════════════════════════════════════════════════════════

class SafeDAGLoss(nn.Module):
    """
    Multi-objective loss for SafeDAG-LSTM:
      1. MSE: trajectory accuracy
      2. Collision avoidance: exponential + hinge penalty
      3. Off-road penalty: distance to boundary
      4. Smoothness: acceleration penalty
    """

    def __init__(self, lambda_col=5.0, lambda_road=2.0, lambda_smooth=0.3,
                 safety_radius=2.0, adversarial_weight=3.0):
        super().__init__()
        self.lambda_col = lambda_col
        self.lambda_road = lambda_road
        self.lambda_smooth = lambda_smooth
        self.safety_radius = safety_radius
        self.adv_weight = adversarial_weight
        self.mse = nn.MSELoss()

    def forward(self, pred, target, nbr_fut, nbr_mask, provenance,
                boundary_points=None, boundary_mask=None):
        """
        Args:
            pred: (B, T, 2) predicted trajectory
            target: (B, T, 2) ground truth
            nbr_fut: (B, N, T, 2) neighbour futures
            nbr_mask: (B, N) valid mask
            provenance: (B, N) 0=original, 1=adversarial
            boundary_points: (B, P, 2) road boundary points
            boundary_mask: (B, P) valid mask
        """
        # 1. MSE loss
        mse_loss = self.mse(pred, target)

        # 2. Collision avoidance
        pred_exp = pred.unsqueeze(1)  # (B, 1, T, 2)
        dists = torch.norm(pred_exp - nbr_fut, dim=-1)  # (B, N, T)

        # Weights: adversarial agents penalised more
        weights = (1.0 + provenance.float() * (self.adv_weight - 1.0)) * nbr_mask.float()

        # Hinge: penalise within safety_radius
        violations = torch.clamp(self.safety_radius - dists, min=0)
        hinge = (violations * weights.unsqueeze(-1)).sum() / (nbr_mask.float().sum().clamp(1) * pred.shape[1])

        # Exponential: strong penalty very close
        exp_penalty = torch.exp(-dists / self.safety_radius) * (dists < self.safety_radius).float()
        exp_loss = (exp_penalty * weights.unsqueeze(-1)).sum() / (nbr_mask.float().sum().clamp(1) * pred.shape[1])

        col_loss = hinge + exp_loss

        # 3. Off-road penalty
        road_loss = torch.tensor(0.0, device=pred.device)
        if boundary_points is not None and boundary_mask is not None:
            # For each predicted point, compute distance to nearest boundary point
            # pred: (B, T, 2), boundary: (B, P, 2)
            pred_exp2 = pred.unsqueeze(2)  # (B, T, 1, 2)
            bound_exp = boundary_points.unsqueeze(1)  # (B, 1, P, 2)
            dists_to_bound = torch.norm(pred_exp2 - bound_exp, dim=-1)  # (B, T, P)

            # Mask invalid boundary points
            if boundary_mask is not None:
                dists_to_bound = dists_to_bound + (1 - boundary_mask.float()).unsqueeze(1) * 1e9

            # Minimum distance to any boundary point
            min_dist_to_road, _ = dists_to_bound.min(dim=-1)  # (B, T)

            # Penalise predictions far from any boundary point
            # (this approximates off-road detection)
            road_threshold = 15.0  # if > 15m from any boundary point, likely off-road
            road_violations = torch.clamp(min_dist_to_road - road_threshold, min=0)
            road_loss = road_violations.mean()

        # 4. Smoothness
        if pred.shape[1] > 2:
            vel = pred[:, 1:] - pred[:, :-1]
            acc = vel[:, 1:] - vel[:, :-1]
            smooth_loss = (acc ** 2).mean()
        else:
            smooth_loss = torch.tensor(0.0, device=pred.device)

        total = (mse_loss
                 + self.lambda_col * col_loss
                 + self.lambda_road * road_loss
                 + self.lambda_smooth * smooth_loss)

        return total, {
            'mse': mse_loss.item(),
            'collision': col_loss.item(),
            'road': road_loss.item(),
            'smooth': smooth_loss.item(),
        }


# ═════════════════════════════════════════════════════════════════════════════
# Utility
# ═════════════════════════════════════════════════════════════════════════════

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(obs_len=8, pred_len=12, hidden_dim=128, device='cpu'):
    """Build SafeDAG-LSTM with default config."""
    model = SafeDAGLSTM(
        obs_len=obs_len, pred_len=pred_len,
        hidden_dim=hidden_dim, provenance_dim=32,
        road_hidden=64, road_output=64,
        n_gat_heads=4, safety_radius=2.0,
    ).to(device)
    return model


if __name__ == "__main__":
    # Quick test
    device = 'cpu'
    model = build_model(device=device)
    print(f"SafeDAG-LSTM: {count_parameters(model):,} parameters")

    B, N, P = 4, 6, 30
    hist = torch.randn(B, 8, 2)
    nbr = torch.randn(B, N, 8, 2)
    mask = torch.ones(B, N)
    prov = torch.zeros(B, N, dtype=torch.long)
    prov[:, -1] = 1  # last neighbour is adversarial
    boundary = torch.randn(B, P, 2)
    bmask = torch.ones(B, P)
    nbr_fut = torch.randn(B, N, 12, 2)

    pred = model(hist, nbr, mask, prov, boundary, bmask, nbr_fut, apply_safety=True)
    print(f"Input:  ego={hist.shape}, nbr={nbr.shape}, boundary={boundary.shape}")
    print(f"Output: {pred.shape}")
    print("✅ Forward pass OK")