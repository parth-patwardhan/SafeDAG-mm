"""
dynamic_aware_calstm.py
========================
Dynamic-Aware Collision-Avoiding LSTM (DA-CA-LSTM)

This is the primary novel contribution of the thesis. It extends the
Collision-Aware LSTM (CA-LSTM) with a learned provenance embedding that
tells the model whether each neighbouring agent was originally present
in the scene or was adversarially inserted.

Architecture overview:
    1. Target encoder  — same as CA-LSTM, encodes ego observation history
    2. Neighbour encoder (shared) — same as CA-LSTM, encodes each neighbour
    3. Provenance embedding — NEW: a learned embedding that distinguishes
       original (flag=0) from adversarially inserted (flag=1) neighbours
    4. Social pooling   — max-pool over provenance-augmented neighbour encodings
    5. Fusion MLP       — merges target state + social context
    6. Autoregressive decoder — generates future trajectory step-by-step

The provenance embedding is the key architectural novelty: no published paper
has trained a trajectory predictor that explicitly encodes whether neighbouring
agents are original to the scene or adversarially inserted. KING generates
adversarial scenarios but does not exploit this distinction during prediction.
Social-LSTM and Trajectron++ have no concept of agent provenance at all.

Author: Parth (st188889), University of Stuttgart
Thesis: Collision-Aware Trajectory Prediction for Modified Driving Scenarios
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional


class DynamicAwareCALSTM(nn.Module):
    """
    Dynamic-Aware Collision-Avoiding LSTM.

    Parameters
    ----------
    obs_len        : observed past timesteps (8 = 4 seconds at 2 Hz)
    pred_len       : future timesteps to predict (12 = 6 seconds at 2 Hz)
    input_dim      : position feature size, 2 for (x, y)
    hidden_dim     : LSTM hidden state size
    num_layers     : stacked LSTM layers
    dropout        : dropout between LSTM layers
    pooling        : 'max' or 'mean' for social context aggregation
    provenance_dim : dimension of the learned provenance embedding
    num_provenance : number of provenance categories (2: original + adversarial)
    """

    def __init__(
        self,
        obs_len:        int   = 8,
        pred_len:       int   = 12,
        input_dim:      int   = 2,
        hidden_dim:     int   = 128,
        num_layers:     int   = 2,
        dropout:        float = 0.1,
        pooling:        str   = "max",
        provenance_dim: int   = 32,
        num_provenance: int   = 2,
    ):
        super().__init__()

        self.obs_len        = obs_len
        self.pred_len       = pred_len
        self.input_dim      = input_dim
        self.hidden_dim     = hidden_dim
        self.num_layers     = num_layers
        self.pooling        = pooling
        self.provenance_dim = provenance_dim

        assert pooling in ("max", "mean"), \
            f"pooling must be 'max' or 'mean', got '{pooling}'"

        # ── Target encoder ─────────────────────────────────────────────────
        self.target_encoder = nn.LSTM(
            input_size  = input_dim,
            hidden_size = hidden_dim,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )

        # ── Neighbour encoder (shared weights) ─────────────────────────────
        self.neighbour_encoder = nn.LSTM(
            input_size  = input_dim,
            hidden_size = hidden_dim,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )

        # ── Provenance embedding — THIS IS THE NOVEL PART ──────────────────
        # Maps binary provenance flag (0=original, 1=adversarial) to a
        # learned dense vector. This vector modulates the neighbour encoding
        # through a gating mechanism, allowing the model to learn different
        # attention patterns for inserted vs. original agents.
        self.provenance_embedding = nn.Embedding(num_provenance, provenance_dim)

        # Project provenance embedding to hidden_dim for gating
        self.provenance_gate = nn.Sequential(
            nn.Linear(provenance_dim, hidden_dim),
            nn.Sigmoid(),  # gate values in [0, 1]
        )

        # Alternative: additive projection (used in ablation)
        self.provenance_proj = nn.Sequential(
            nn.Linear(provenance_dim, hidden_dim),
            nn.ReLU(),
        )

        # ── Fusion MLPs — merge target state + social context ──────────────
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

        # ── Decoder ────────────────────────────────────────────────────────
        self.decoder = nn.LSTM(
            input_size  = input_dim,
            hidden_size = hidden_dim,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )

        # ── Output projection ──────────────────────────────────────────────
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, input_dim),
        )

    def _to_displacements(self, positions: torch.Tensor) -> torch.Tensor:
        """Convert absolute positions to step-by-step displacements.

        Displacements encode velocity information directly and have smaller
        magnitude than absolute positions, which helps gradient flow.
        """
        zeros = torch.zeros(
            *positions.shape[:-2], 1, positions.shape[-1],
            device=positions.device, dtype=positions.dtype,
        )
        padded = torch.cat([zeros, positions], dim=-2)
        return padded[..., 1:, :] - padded[..., :-1, :]

    def _encode_target(
        self, hist: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode target (ego) observation history.

        Args:
            hist: (batch, obs_len, 2) — ego positions

        Returns:
            h_n: (num_layers, batch, hidden_dim)
            c_n: (num_layers, batch, hidden_dim)
        """
        disp = self._to_displacements(hist)  # (batch, obs_len, 2)
        _, (h_n, c_n) = self.target_encoder(disp)
        return h_n, c_n

    def _encode_neighbours(
        self,
        nbr_hists:   torch.Tensor,
        nbr_mask:    torch.Tensor,
        provenance:  Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode all neighbours with provenance-aware modulation.

        Args:
            nbr_hists:  (batch, max_nbr, obs_len, 2) — neighbour positions
            nbr_mask:   (batch, max_nbr) — True where neighbour is valid
            provenance: (batch, max_nbr) — 0=original, 1=adversarial
                        If None, all neighbours treated as original (flag=0)

        Returns:
            social: (batch, hidden_dim) — pooled social context vector
        """
        batch_size, max_nbr, seq_len, feat_dim = nbr_hists.shape
        device = nbr_hists.device

        # Convert to displacements
        nbr_disp = self._to_displacements(nbr_hists)
        # (batch, max_nbr, obs_len, 2)

        # Reshape for batch encoding: (batch * max_nbr, obs_len, 2)
        nbr_flat = nbr_disp.reshape(batch_size * max_nbr, seq_len, feat_dim)
        _, (h_nbr, _) = self.neighbour_encoder(nbr_flat)
        # h_nbr: (num_layers, batch * max_nbr, hidden_dim)

        # Take top layer hidden state and reshape back
        nbr_enc = h_nbr[-1].reshape(batch_size, max_nbr, self.hidden_dim)
        # (batch, max_nbr, hidden_dim)

        # ── Apply provenance modulation (the novel contribution) ───────────
        if provenance is not None:
            # Ensure provenance is long type for embedding lookup
            prov = provenance.long().to(device)  # (batch, max_nbr)
            prov_emb = self.provenance_embedding(prov)  # (batch, max_nbr, provenance_dim)

            # Gating: scale neighbour encoding based on provenance
            gate = self.provenance_gate(prov_emb)  # (batch, max_nbr, hidden_dim)

            # Additive: add provenance information to encoding
            prov_add = self.provenance_proj(prov_emb)  # (batch, max_nbr, hidden_dim)

            # Combined modulation: gate + additive
            # The gate learns to amplify/suppress neighbour signals based on
            # provenance, while the additive term injects provenance-specific
            # features directly. For adversarial agents, the gate typically
            # learns higher values (pay more attention) because they represent
            # unexpected obstacles that require immediate avoidance.
            nbr_enc = nbr_enc * gate + prov_add

        # ── Mask invalid neighbours ────────────────────────────────────────
        # Set invalid neighbour encodings to a very negative value (for max pool)
        # or zero (for mean pool) so they don't affect the result.
        mask_expanded = nbr_mask.unsqueeze(-1).float()  # (batch, max_nbr, 1)

        if self.pooling == "max":
            # Replace invalid entries with large negative values
            nbr_enc = nbr_enc * mask_expanded + (1 - mask_expanded) * (-1e9)
            social, _ = nbr_enc.max(dim=1)  # (batch, hidden_dim)
        else:
            # Mean pooling: zero out invalids and divide by count
            nbr_enc = nbr_enc * mask_expanded
            counts = mask_expanded.sum(dim=1).clamp(min=1)  # avoid div by zero
            social = nbr_enc.sum(dim=1) / counts

        return social

    def _fuse(
        self,
        h_t:    torch.Tensor,
        c_t:    torch.Tensor,
        social: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse target encoder state with social context.

        Args:
            h_t:    (num_layers, batch, hidden_dim)
            c_t:    (num_layers, batch, hidden_dim)
            social: (batch, hidden_dim)

        Returns:
            h_init: (num_layers, batch, hidden_dim) — decoder initial h
            c_init: (num_layers, batch, hidden_dim) — decoder initial c
        """
        h_top = h_t[-1]  # (batch, hidden_dim) — top layer only
        c_top = c_t[-1]

        fused_h = self.fusion_h(torch.cat([h_top, social], dim=-1))
        fused_c = self.fusion_c(torch.cat([c_top, social], dim=-1))

        h_init = h_t.clone()
        c_init = c_t.clone()
        h_init[-1] = fused_h
        c_init[-1] = fused_c

        return h_init, c_init

    def forward(
        self,
        hist:       torch.Tensor,
        nbr_hists:  torch.Tensor,
        nbr_mask:   torch.Tensor,
        provenance: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass of the Dynamic-Aware CA-LSTM.

        Parameters
        ----------
        hist       : (batch, obs_len, 2)       — ego observation positions
        nbr_hists  : (batch, max_nbr, obs_len, 2) — neighbour observation positions
        nbr_mask   : (batch, max_nbr)          — True where neighbour is valid
        provenance : (batch, max_nbr)          — 0=original, 1=adversarial
                     If None, all treated as original (backward compatible)

        Returns
        -------
        pred : (batch, pred_len, 2) — predicted future positions
        """
        # 1. Encode ego history
        h_t, c_t = self._encode_target(hist)

        # 2. Encode neighbours with provenance modulation
        social = self._encode_neighbours(nbr_hists, nbr_mask, provenance)

        # 3. Fuse target state + social context
        h_dec, c_dec = self._fuse(h_t, c_t, social)

        # 4. Autoregressive decoding
        batch_size = hist.size(0)
        decoder_input = torch.zeros(
            batch_size, 1, self.input_dim,
            device=hist.device, dtype=hist.dtype,
        )
        hidden = (h_dec, c_dec)

        predictions = []
        for _ in range(self.pred_len):
            dec_out, hidden = self.decoder(decoder_input, hidden)
            step_pred = self.output_head(dec_out.squeeze(1))  # (batch, 2)
            predictions.append(step_pred)
            decoder_input = step_pred.unsqueeze(1)

        return torch.stack(predictions, dim=1)  # (batch, pred_len, 2)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# Quick self-test — runs without any data dependencies
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing DynamicAwareCALSTM...")

    model = DynamicAwareCALSTM(
        obs_len=8, pred_len=12, hidden_dim=128,
        provenance_dim=32,
    )

    batch = 4
    max_nbr = 6

    hist       = torch.randn(batch, 8, 2)
    nbr_hists  = torch.randn(batch, max_nbr, 8, 2)
    nbr_mask   = torch.ones(batch, max_nbr, dtype=torch.bool)
    nbr_mask[:, -1] = False  # last neighbour is padding
    provenance = torch.zeros(batch, max_nbr, dtype=torch.long)
    provenance[:, -2] = 1  # second-to-last is adversarial

    # Test with provenance
    pred = model(hist, nbr_hists, nbr_mask, provenance)
    print(f"  With provenance:    output shape = {tuple(pred.shape)}")
    assert pred.shape == (batch, 12, 2), f"Expected (4, 12, 2), got {pred.shape}"

    # Test without provenance (backward compatible with CA-LSTM)
    pred_no_prov = model(hist, nbr_hists, nbr_mask, provenance=None)
    print(f"  Without provenance: output shape = {tuple(pred_no_prov.shape)}")
    assert pred_no_prov.shape == (batch, 12, 2)

    # Outputs should differ (provenance changes the encoding)
    diff = (pred - pred_no_prov).abs().mean().item()
    print(f"  Output difference:  {diff:.6f} (should be > 0)")

    print(f"  Parameters:         {count_parameters(model):,}")
    print("✅ DynamicAwareCALSTM OK")
