"""
Random Patch Masking for Audio-JEPA.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RandomPatchMasking(nn.Module):
    """
    Randomly mask a percentage of patch embeddings.

    Input:
        (B, N, D)

    Output:
        visible_patches
        visible_indices
        masked_indices
    """

    def __init__(self, mask_ratio: float = 0.4):
        super().__init__()

        if not (0.0 < mask_ratio < 1.0):
            raise ValueError("mask_ratio must be between 0 and 1.")

        self.mask_ratio = mask_ratio

    def forward(self, patches: torch.Tensor):

        B, N, D = patches.shape

        num_keep = int(N * (1.0 - self.mask_ratio))

        visible_batch = []
        visible_indices_batch = []
        masked_indices_batch = []

        for b in range(B):

            permutation = torch.randperm(N, device=patches.device)

            visible_idx = permutation[:num_keep]

            masked_idx = permutation[num_keep:]

            visible_batch.append(
                patches[b, visible_idx]
            )

            visible_indices_batch.append(visible_idx)

            masked_indices_batch.append(masked_idx)

        visible_batch = torch.stack(visible_batch)

        return (
            visible_batch,
            visible_indices_batch,
            masked_indices_batch,
        )