"""
JEPA Predictor for Audio-JEPA.

Receives visible context representations, reconstructs full spatio-temporal
sequence with target-position-encoded mask tokens, and predicts masked latent representations.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class AudioJEPAPredictor(nn.Module):
    """
    Transformer predictor for Audio-JEPA.

    Injects learned mask tokens combined with spatial-temporal positional
    embeddings to predict the latent representations of masked positions.
    """

    def __init__(
        self,
        embedding_dim: int = 768,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_patches: int = 256,
    ):
        super().__init__()

        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})."
            )

        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.max_patches = max_patches

        self.input_projection = nn.Linear(embedding_dim, hidden_dim)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        nn.init.normal_(self.mask_token, mean=0.0, std=0.02)

        self.predictor_pos_embedding = nn.Parameter(
            torch.zeros(1, max_patches, hidden_dim)
        )
        nn.init.trunc_normal_(self.predictor_pos_embedding, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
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

        self.norm = nn.LayerNorm(hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, embedding_dim)

    def forward(
        self,
        visible_context: torch.Tensor,
        visible_indices: list[torch.Tensor],
        masked_indices: list[torch.Tensor],
        num_patches: int,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        visible_context : torch.Tensor
            Context encoder output, shape (B, N_vis, D)
        visible_indices : list[torch.Tensor]
            Visible indices per batch item
        masked_indices : list[torch.Tensor]
            Masked indices per batch item
        num_patches : int
            Total number of patches in full spectrogram

        Returns
        -------
        torch.Tensor
            Predicted representations for masked patches, shape (B, N_masked, D)
        """
        B = visible_context.shape[0]
        device = visible_context.device

        # Project visible embeddings into predictor space
        visible = self.input_projection(visible_context)

        # Initialize sequence with mask tokens + predictor positional embeddings
        pos_emb = self.predictor_pos_embedding[:, :num_patches]
        sequence = (self.mask_token + pos_emb).expand(B, -1, -1).clone()

        # Place visible context representations at their respective positions
        for b in range(B):
            vis_idx = visible_indices[b].to(device)
            sequence[b, vis_idx] = visible[b] + pos_emb[0, vis_idx]

        # Predict through Transformer layers
        sequence = self.transformer(sequence)
        sequence = self.norm(sequence)
        sequence = self.output_projection(sequence)

        # Extract predictions for masked positions
        predictions = []
        for b in range(B):
            msk_idx = masked_indices[b].to(device)
            predictions.append(sequence[b, msk_idx])

        # If all samples have identical number of masked tokens, stack
        if all(p.shape[0] == predictions[0].shape[0] for p in predictions):
            return torch.stack(predictions)
        return torch.cat(predictions, dim=0)