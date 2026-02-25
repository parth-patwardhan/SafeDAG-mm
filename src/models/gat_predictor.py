"""
gat_predictor.py
----------------
Graph Attention Network Trajectory Predictor — Phase 4 thesis contribution.

This model replaces the LSTM max-pooling social aggregation from Phase 3
with a proper Graph Attention Network (GAT). Each agent is a node in a
directed graph, and edges encode spatial proximity and relative velocity.

Why GAT over max-pooling?
-------------------------
Max-pooling (Phase 3) treats all neighbours symmetrically — it takes the
maximum feature across all agents regardless of their direction, distance,
or relative speed. This is a strong approximation that works reasonably well
but loses a lot of structural information.

A Graph Attention Network learns *asymmetric* pairwise influence weights:
agent A following closely behind agent B should be heavily influenced by B
(needs to brake/swerve if B slows), while B is barely influenced by A. This
directional, distance-weighted interaction is exactly what max-pooling cannot
capture, and is why graph-based models dominate the trajectory prediction
leaderboards (GRIP++, Trajectron++, HIVT).

Architecture
------------
    Target + Neighbour histories (obs_len, 2)
           │
    ┌──────▼──────┐
    │  Shared     │  Same LSTM encoder for all agents
    │  LSTM Enc   │  (target and neighbours share weights)
    └──────┬──────┘
           │ node features h_i ∈ R^d  for each agent i
           │
    ┌──────▼──────┐
    │    GAT      │  Multi-head graph attention over agent graph
    │  Layer 1    │  e_ij = proximity + relative velocity edge features
    └──────┬──────┘
           │
    ┌──────▼──────┐
    │    GAT      │  Second GAT layer — deeper interaction reasoning
    │  Layer 2    │
    └──────┬──────┘
           │ updated target node feature h_0'
           │
    ┌──────▼──────┐
    │   Decoder   │  Autoregressive LSTM
    │    LSTM     │
    └──────┬──────┘
           │
    ┌──────▼──────┐
    │ Output Head │  Linear → (x, y)
    └──────┬──────┘
           │
    prediction (pred_len, 2)

Edge features
-------------
For each (target, neighbour) pair we compute:
  - Relative position: (nbr_x - tgt_x, nbr_y - tgt_y)
  - Relative velocity: (nbr_vx - tgt_vx, nbr_vy - tgt_vy)
  - Distance: ||nbr_pos - tgt_pos||
  - Bearing: atan2(dy, dx)

These are concatenated and projected to the attention key space.

Author : Parth (st188889), University of Stuttgart
Thesis : Collision-Aware Trajectory Prediction for Modified Driving Scenarios
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class EdgeFeatureEncoder(nn.Module):
    """
    Encodes pairwise geometric relationship between two agents into
    a fixed-size edge feature vector.

    Input per pair: relative position (2) + relative velocity (2)
                    + distance (1) + bearing (1) = 6 features
    Output: edge_dim features
    """

    def __init__(self, edge_dim: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(6, edge_dim),
            nn.ReLU(),
            nn.Linear(edge_dim, edge_dim),
        )

    def forward(
        self,
        tgt_pos: torch.Tensor,   # (batch, 2)
        tgt_vel: torch.Tensor,   # (batch, 2)
        nbr_pos: torch.Tensor,   # (batch, max_nbr, 2)
        nbr_vel: torch.Tensor,   # (batch, max_nbr, 2)
    ) -> torch.Tensor:
        """
        Returns
        -------
        edge_feats : (batch, max_nbr, edge_dim)
        """
        batch_size, max_nbr, _ = nbr_pos.shape

        # Expand target for broadcasting
        tgt_pos_exp = tgt_pos.unsqueeze(1).expand_as(nbr_pos)
        tgt_vel_exp = tgt_vel.unsqueeze(1).expand_as(nbr_vel)

        rel_pos = nbr_pos - tgt_pos_exp          # (batch, max_nbr, 2)
        rel_vel = nbr_vel - tgt_vel_exp          # (batch, max_nbr, 2)
        dist    = torch.norm(rel_pos, dim=-1, keepdim=True)   # (batch, max_nbr, 1)
        bearing = torch.atan2(
            rel_pos[..., 1:2], rel_pos[..., 0:1] + 1e-8
        )                                         # (batch, max_nbr, 1)

        edge_input = torch.cat([rel_pos, rel_vel, dist, bearing], dim=-1)
        return self.mlp(edge_input)               # (batch, max_nbr, edge_dim)


class GATLayer(nn.Module):
    """
    Single Graph Attention Layer for agent interaction.

    For each target node, computes attention weights over all valid
    neighbour nodes using both node features and edge features.
    The output is a weighted sum of neighbour value projections.

    Parameters
    ----------
    node_dim  : input node feature dimension
    edge_dim  : edge feature dimension
    out_dim   : output node feature dimension
    n_heads   : number of attention heads
    dropout   : attention dropout
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        out_dim:  int,
        n_heads:  int = 4,
        dropout:  float = 0.1,
    ):
        super().__init__()
        assert out_dim % n_heads == 0
        self.n_heads  = n_heads
        self.head_dim = out_dim // n_heads
        self.out_dim  = out_dim

        # Query from target node
        self.W_q = nn.Linear(node_dim, out_dim, bias=False)
        # Key from neighbour node + edge features
        self.W_k = nn.Linear(node_dim + edge_dim, out_dim, bias=False)
        # Value from neighbour node
        self.W_v = nn.Linear(node_dim, out_dim, bias=False)
        # Output projection
        self.W_o = nn.Linear(out_dim, out_dim)

        self.dropout   = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(out_dim)

        self.scale = self.head_dim ** -0.5

    def forward(
        self,
        tgt_feat:   torch.Tensor,   # (batch, node_dim)  — target node
        nbr_feat:   torch.Tensor,   # (batch, max_nbr, node_dim)
        edge_feat:  torch.Tensor,   # (batch, max_nbr, edge_dim)
        nbr_mask:   torch.Tensor,   # (batch, max_nbr) bool
    ) -> torch.Tensor:
        """
        Returns
        -------
        out : (batch, out_dim)  updated target node feature
        """
        batch_size, max_nbr, _ = nbr_feat.shape
        B, H, D = batch_size, self.n_heads, self.head_dim

        # Query: from target
        Q = self.W_q(tgt_feat)                          # (B, out_dim)
        Q = Q.view(B, H, D)                             # (B, H, D)

        # Key: from neighbour + edge
        nbr_edge = torch.cat([nbr_feat, edge_feat], dim=-1)  # (B, N, node+edge)
        K = self.W_k(nbr_edge)                          # (B, N, out_dim)
        K = K.view(B, max_nbr, H, D).transpose(1, 2)   # (B, H, N, D)

        # Value: from neighbour
        V = self.W_v(nbr_feat)                          # (B, N, out_dim)
        V = V.view(B, max_nbr, H, D).transpose(1, 2)   # (B, H, N, D)

        # Attention scores
        Q_exp = Q.unsqueeze(2)                          # (B, H, 1, D)
        scores = (Q_exp * K).sum(dim=-1) * self.scale   # (B, H, N)

        # Mask padding neighbours
        mask_exp = nbr_mask.unsqueeze(1).expand(B, H, max_nbr)  # (B, H, N)
        scores = scores.masked_fill(~mask_exp, float('-inf'))

        # Softmax — if all neighbours are masked, avoid NaN
        attn = torch.softmax(scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.dropout(attn)                       # (B, H, N)

        # Weighted sum of values
        attn_exp = attn.unsqueeze(-1)                   # (B, H, N, 1)
        out = (attn_exp * V).sum(dim=2)                 # (B, H, D)
        out = out.view(B, self.out_dim)                 # (B, out_dim)

        # Output projection + residual
        out = self.W_o(out)
        # Residual connection (project tgt_feat if dims differ)
        if tgt_feat.shape[-1] == self.out_dim:
            out = self.layer_norm(out + tgt_feat)
        else:
            out = self.layer_norm(out)

        return out


class GATPredictor(nn.Module):
    """
    Graph Attention Network trajectory predictor with collision-aware training.

    Parameters
    ----------
    obs_len    : observed timesteps (default 4)
    pred_len   : predicted timesteps (default 6)
    input_dim  : position dimensions (default 2)
    hidden_dim : LSTM and GAT hidden size (default 128)
    edge_dim   : edge feature dimension (default 64)
    n_heads    : GAT attention heads (default 4)
    num_layers : LSTM layers (default 2)
    dropout    : dropout rate (default 0.1)
    """

    def __init__(
        self,
        obs_len:    int   = 4,
        pred_len:   int   = 6,
        input_dim:  int   = 2,
        hidden_dim: int   = 128,
        edge_dim:   int   = 64,
        n_heads:    int   = 4,
        num_layers: int   = 2,
        dropout:    float = 0.1,
    ):
        super().__init__()
        self.obs_len    = obs_len
        self.pred_len   = pred_len
        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim

        # ── Shared LSTM encoder (same weights for target + all neighbours) ─
        self.encoder = nn.LSTM(
            input_size  = input_dim,
            hidden_size = hidden_dim,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )

        # ── Edge feature encoder ─────────────────────────────────────────
        self.edge_encoder = EdgeFeatureEncoder(edge_dim=edge_dim)

        # ── Two GAT layers ───────────────────────────────────────────────
        self.gat1 = GATLayer(
            node_dim = hidden_dim,
            edge_dim = edge_dim,
            out_dim  = hidden_dim,
            n_heads  = n_heads,
            dropout  = dropout,
        )
        self.gat2 = GATLayer(
            node_dim = hidden_dim,
            edge_dim = edge_dim,
            out_dim  = hidden_dim,
            n_heads  = n_heads,
            dropout  = dropout,
        )

        # ── Decoder LSTM ─────────────────────────────────────────────────
        self.decoder = nn.LSTM(
            input_size  = input_dim,
            hidden_size = hidden_dim,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )

        # ── Cell state fusion (graph-updated h → decoder init) ──────────
        self.fusion_h = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.fusion_c = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # ── Output head ──────────────────────────────────────────────────
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, input_dim),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _to_displacements(self, positions: torch.Tensor) -> torch.Tensor:
        zeros  = torch.zeros(
            *positions.shape[:-2], 1, positions.shape[-1],
            device=positions.device, dtype=positions.dtype
        )
        padded = torch.cat([zeros, positions], dim=-2)
        return padded[..., 1:, :] - padded[..., :-1, :]

    def _encode(self, traj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a trajectory. traj: (..., obs_len, 2) → h_n, c_n"""
        orig_shape = traj.shape[:-2]
        flat = traj.reshape(-1, self.obs_len, self.input_dim)
        disps = self._to_displacements(flat)
        _, (h_n, c_n) = self.encoder(disps)
        # h_n: (num_layers, batch*N, hidden_dim)
        h_n = h_n.transpose(0, 1).reshape(*orig_shape, -1)  # (..., layers*hidden)
        c_n = c_n.transpose(0, 1).reshape(*orig_shape, -1)
        return h_n, c_n

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        hist:      torch.Tensor,   # (batch, obs_len, 2)
        nbr_hists: torch.Tensor,   # (batch, max_nbr, obs_len, 2)
        nbr_mask:  torch.Tensor,   # (batch, max_nbr) bool
    ) -> torch.Tensor:
        """
        Returns
        -------
        pred : (batch, pred_len, 2)
        """
        batch_size, max_nbr, _, _ = nbr_hists.shape
        num_layers = self.encoder.num_layers
        D = self.hidden_dim

        # ── 1. Encode target history ─────────────────────────────────
        tgt_disps = self._to_displacements(hist)
        _, (h_tgt, c_tgt) = self.encoder(tgt_disps)
        # h_tgt: (num_layers, batch, D)
        tgt_node = h_tgt[-1]   # top layer: (batch, D)
        c_top    = c_tgt[-1]   # (batch, D)

        # ── 2. Encode all neighbour histories ────────────────────────
        nbr_flat  = nbr_hists.view(batch_size * max_nbr, self.obs_len, self.input_dim)
        nbr_disps = self._to_displacements(nbr_flat)
        _, (h_nbr, _) = self.encoder(nbr_disps)
        nbr_nodes = h_nbr[-1].view(batch_size, max_nbr, D)   # (B, N, D)

        # ── 3. Compute edge features ─────────────────────────────────
        # Use last observed position and estimated velocity
        tgt_pos = hist[:, -1, :]                         # (B, 2)
        tgt_vel = hist[:, -1, :] - hist[:, -2, :]        # (B, 2)
        nbr_pos = nbr_hists[:, :, -1, :]                 # (B, N, 2)
        nbr_vel = nbr_hists[:, :, -1, :] - nbr_hists[:, :, -2, :]  # (B, N, 2)

        edge_feats = self.edge_encoder(tgt_pos, tgt_vel, nbr_pos, nbr_vel)
        # (B, N, edge_dim)

        # ── 4. Two GAT layers ────────────────────────────────────────
        tgt_node = self.gat1(tgt_node, nbr_nodes, edge_feats, nbr_mask)
        tgt_node = self.gat2(tgt_node, nbr_nodes, edge_feats, nbr_mask)
        # tgt_node: (B, D) — now graph-aware

        # ── 5. Fuse graph-updated node with original encoder state ───
        fused_h = self.fusion_h(torch.cat([tgt_node, h_tgt[-1]], dim=-1))
        fused_c = self.fusion_c(torch.cat([tgt_node, c_top],     dim=-1))

        # Rebuild full LSTM state
        h_dec = h_tgt.clone()
        c_dec = c_tgt.clone()
        h_dec[-1] = fused_h
        c_dec[-1] = fused_c

        # ── 6. Autoregressive decoding ───────────────────────────────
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

        return torch.stack(predictions, dim=1)   # (B, pred_len, 2)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = GATPredictor(obs_len=4, pred_len=6, hidden_dim=128, n_heads=4)
    print(model)

    hist      = torch.randn(8, 4, 2)
    nbr_hists = torch.randn(8, 10, 4, 2)
    nbr_mask  = torch.ones(8, 10, dtype=torch.bool)
    nbr_mask[:, 6:] = False

    pred = model(hist, nbr_hists, nbr_mask)
    print(f"\nInput  hist     : {tuple(hist.shape)}")
    print(f"Input  nbr_hists: {tuple(nbr_hists.shape)}")
    print(f"Output pred     : {tuple(pred.shape)}")
    print(f"Params          : {count_parameters(model):,}")
    print("\n✅ GATPredictor works correctly!")
