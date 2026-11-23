"""
EMA Target Encoder for Audio-JEPA.

The target encoder maintains an exponential moving average (EMA) of the
context encoder parameters and produces stable target representations for
masked prediction.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.encoder import AudioJEPAEncoder


class AudioJEPATargetEncoder(nn.Module):
    """
    EMA Target Encoder for Audio-JEPA.
    Parameters are non-trainable via backpropagation and updated via EMA.
    """

    def __init__(
        self,
        embedding_dim: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.encoder = AudioJEPAEncoder(
            embedding_dim=embedding_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
        )

        # Freeze all parameters
        for parameter in self.parameters():
            parameter.requires_grad = False

    @torch.no_grad()
    def update_from_encoder(
        self,
        encoder: nn.Module,
        decay: float = 0.996,
    ):
        """
        Update target encoder parameters using EMA.
        target = decay * target + (1 - decay) * encoder
        """
        if not 0.0 <= decay <= 1.0:
            raise ValueError(f"EMA decay must be in [0, 1]. Got {decay}.")

        target_model = self.encoder if hasattr(self, "encoder") else self
        source_model = encoder.encoder if hasattr(encoder, "encoder") else encoder

        for target_p, source_p in zip(target_model.parameters(), source_model.parameters()):
            target_p.data.mul_(decay).add_(source_p.data, alpha=1.0 - decay)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Generate target representations for full or masked patches.
        """
        return self.encoder(x)