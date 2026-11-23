"""
Patch Embedding for Audio-JEPA.

Converts 2D Mel spectrograms into a sequence of patch embeddings with
learnable positional embeddings. Supports flexible 2D rectangular patch sizes
(e.g., 16x8 or 16x4) and automatic padding to preserve all temporal frames.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding(nn.Module):
    """
    Converts a Mel spectrogram of shape (B, 1, H, W) into patch embeddings (B, N, D).

    Parameters
    ----------
    in_channels : int
        Number of input channels (1 for spectrograms).
    patch_size : int | tuple[int, int]
        Patch dimensions (freq_patch, time_patch) or single int for square patches.
    embedding_dim : int
        Transformer embedding dimension D (e.g. 768).
    max_patches : int
        Maximum number of patches supported for positional embeddings.
    """

    def __init__(
        self,
        in_channels: int = 1,
        patch_size: int | tuple[int, int] = (16, 8),
        embedding_dim: int = 768,
        max_patches: int = 256,
    ):
        super().__init__()

        if isinstance(patch_size, int):
            self.patch_size = (patch_size, patch_size)
        else:
            self.patch_size = (int(patch_size[0]), int(patch_size[1]))

        self.embedding_dim = embedding_dim
        self.max_patches = max_patches

        self.projection = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embedding_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )

        self.position_embedding = nn.Parameter(
            torch.zeros(1, max_patches, embedding_dim)
        )
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Mel spectrogram tensor of shape (B, 1, H, W) or (B, H, W).

        Returns
        -------
        torch.Tensor
            Patch embeddings with positional encodings added, shape (B, N, D).
        """
        if x.ndim == 3:
            x = x.unsqueeze(1)

        B, C, H, W = x.shape
        pf, pt = self.patch_size

        # Pad height and width to ensure exact integer division
        pad_h = (pf - (H % pf)) % pf
        pad_w = (pt - (W % pt)) % pt
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        # Project patches
        x = self.projection(x)  # (B, D, H_p, W_p)
        B, D, H_p, W_p = x.shape
        num_patches = H_p * W_p

        if num_patches > self.max_patches:
            raise ValueError(
                f"Number of patches ({num_patches}) exceeds max_patches ({self.max_patches})."
            )

        # Flatten spatial-temporal dimensions to sequence: (B, N, D)
        x = x.flatten(2).transpose(1, 2)

        # Add positional embedding
        x = x + self.position_embedding[:, :num_patches]

        return x