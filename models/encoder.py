"""
Transformer Context Encoder for Audio-JEPA.

Processes visible patch representations with Pre-LN Transformer layers.
Supports multi-layer representation extraction with layer-specific LayerNorm
and configurable aggregation (concatenation or learnable softmax fusion).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AudioJEPAEncoder(nn.Module):
    """
    Transformer encoder used by Audio-JEPA.

    Input:
        (B, N_visible, D)
    Output:
        (B, N_visible, D) or (B, N_visible, D * return_layers) if return_layers > 1 and fusion_mode="concat"
    """

    def __init__(
        self,
        embedding_dim: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.num_heads = num_heads

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        # Independent LayerNorm per transformer layer to prevent shared LayerNorm parameter distortion
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(embedding_dim) for _ in range(num_layers)
        ])

        # Learnable layer-wise weighting parameter for adaptive multi-layer fusion
        self.layer_weights = nn.Parameter(torch.ones(num_layers))

    def forward(
        self,
        x: torch.Tensor,
        return_layers: int = 1,
        fusion_mode: str = "concat",
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Input token sequence of shape (B, N, D).
        return_layers : int
            Number of trailing transformer layers to extract. If 1, returns the final layer.
        fusion_mode : str
            Mode for combining multi-layer features: "concat" (default) or "weighted" / "fusion".

        Returns
        -------
        torch.Tensor
            Encoded representation tensor of shape (B, N, D * return_layers) or (B, N, D).
        """
        hidden_states = []
        for i, layer in enumerate(self.transformer.layers):
            x = layer(x)
            # Apply layer-specific LayerNorm
            hidden_states.append(self.layer_norms[i](x))

        if return_layers <= 1:
            return hidden_states[-1]

        selected_norms = hidden_states[-return_layers:]

        if fusion_mode == "concat":
            return torch.cat(selected_norms, dim=-1)
        elif fusion_mode in ("weighted", "fusion"):
            # Softmax-weighted aggregation across selected trailing layers
            weights = F.softmax(self.layer_weights[-return_layers:], dim=0)  # (return_layers,)
            stacked = torch.stack(selected_norms, dim=-1)  # (B, N, D, return_layers)
            return (stacked * weights).sum(dim=-1)  # (B, N, D)
        else:
            raise ValueError(f"Unknown fusion_mode: '{fusion_mode}'. Expected 'concat' or 'weighted'.")

    def unfreeze_top_layers(self, num_top_layers: int = 3):
        """
        Unfreeze the top N transformer layers while keeping lower layers frozen.
        Enables selective backbone fine-tuning on subtle murmur patterns.
        """
        # Freeze all parameters first
        for param in self.parameters():
            param.requires_grad = False

        # Unfreeze top transformer blocks and layer norms
        num_top_layers = min(num_top_layers, self.num_layers)
        for layer in self.transformer.layers[-num_top_layers:]:
            for param in layer.parameters():
                param.requires_grad = True

        for ln in self.layer_norms[-num_top_layers:]:
            for param in ln.parameters():
                param.requires_grad = True

        self.layer_weights.requires_grad = True