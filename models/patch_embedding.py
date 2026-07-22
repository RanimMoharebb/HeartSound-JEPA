"""
Patch Embedding for Audio-JEPA.

Converts a Mel spectrogram into a sequence of patch embeddings.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    """
    Convert a Mel spectrogram into patch embeddings.

    Input:
        (B, 1, H, W)

    Output:
        (B, Num_Patches, Embedding_Dim)
    """

    def __init__(
        self,
        in_channels: int = 1,
        patch_size: int = 16,
        embedding_dim: int = 768,
    ):

        super().__init__()

        self.patch_size = patch_size
        self.embedding_dim = embedding_dim

        self.projection = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embedding_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x):

        """
        Parameters
        ----------
        x
            (B,1,H,W)

        Returns
        -------
        Tensor

            (B,N,D)
        """

        x = self.projection(x)

        B, D, H, W = x.shape

        x = x.flatten(2)

        x = x.transpose(1, 2)

        return x