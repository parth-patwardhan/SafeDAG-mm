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
