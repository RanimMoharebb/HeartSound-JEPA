"""
Patch Masking Strategies for Audio-JEPA.

Supports:
1. Multi-Block Masking (Audio-JEPA standard): masks contiguous blocks of time-frequency
   regions, preventing trivial spatial interpolation and enforcing global semantic reasoning.
2. Random Patch Masking: random permutation masking.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import random


class RandomPatchMasking(nn.Module):
    """
    Uniform random patch masking.
    """

    def __init__(self, mask_ratio: float = 0.5):
        super().__init__()
        if not (0.0 < mask_ratio < 1.0):
            raise ValueError("mask_ratio must be between 0 and 1.")
        self.mask_ratio = mask_ratio

    def forward(self, patches: torch.Tensor):
        """
        Parameters
        ----------
        patches : torch.Tensor
            Shape (B, N, D)

        Returns
        -------
        tuple: (visible_patches, visible_indices, masked_indices)
        """
        B, N, D = patches.shape
        num_keep = max(1, int(N * (1.0 - self.mask_ratio)))

        visible_batch = []
        visible_indices_batch = []
        masked_indices_batch = []

        for b in range(B):
            perm = torch.randperm(N, device=patches.device)
            vis_idx = perm[:num_keep]
            msk_idx = perm[num_keep:]

            visible_batch.append(patches[b, vis_idx])
            visible_indices_batch.append(vis_idx)
            masked_indices_batch.append(msk_idx)

        visible_batch = torch.stack(visible_batch)
        return visible_batch, visible_indices_batch, masked_indices_batch


class BlockMasking(nn.Module):
    """
    Multi-Block Masking for Audio-JEPA.

    Masks contiguous blocks in the (H_p, W_p) patch grid to prevent trivial
    local interpolation across adjacent time/frequency bins, ensuring constant
    number of visible/masked tokens per sample for efficient batch tensor ops.
    """

    def __init__(
        self,
        grid_size: tuple[int, int] = (8, 10),
        mask_ratio: float = 0.5,
        num_blocks: int = 4,
        min_block_size: tuple[int, int] = (2, 2),
        max_block_size: tuple[int, int] = (4, 4),
    ):
        super().__init__()
        self.grid_size = grid_size
        self.mask_ratio = mask_ratio
        self.num_blocks = num_blocks
        self.min_block_size = min_block_size
        self.max_block_size = max_block_size

    def forward(self, patches: torch.Tensor):
        B, N, D = patches.shape
        device = patches.device
        Hp, Wp = self.grid_size

        if Hp * Wp != N:
            Hp = 8
            Wp = max(1, N // Hp)

        target_masked = max(1, min(N - 1, int(N * self.mask_ratio)))
        target_visible = N - target_masked

        visible_batch = []
        visible_indices_batch = []
        masked_indices_batch = []

        for b in range(B):
            mask_grid = torch.zeros((Hp, Wp), dtype=torch.bool, device=device)

            for _ in range(self.num_blocks * 3):
                if mask_grid.sum().item() >= target_masked:
                    break

                bh = random.randint(self.min_block_size[0], min(self.max_block_size[0], Hp))
                bw = random.randint(self.min_block_size[1], min(self.max_block_size[1], Wp))

                top = random.randint(0, max(0, Hp - bh))
                left = random.randint(0, max(0, Wp - bw))

                mask_grid[top : top + bh, left : left + bw] = True

            flat_mask = mask_grid.flatten()[:N]
            masked_candidates = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
            visible_candidates = torch.nonzero(~flat_mask, as_tuple=False).squeeze(-1)

            # Enforce exact target_masked and target_visible count across all batch items
            if len(masked_candidates) >= target_masked:
                perm = torch.randperm(len(masked_candidates), device=device)
                masked_idx = masked_candidates[perm[:target_masked]]
                # The rest are visible
                all_idx = torch.ones(N, dtype=torch.bool, device=device)
                all_idx[masked_idx] = False
                visible_idx = torch.nonzero(all_idx, as_tuple=False).squeeze(-1)
            else:
                needed = target_masked - len(masked_candidates)
                perm = torch.randperm(len(visible_candidates), device=device)
                add_masked = visible_candidates[perm[:needed]]
                masked_idx = torch.cat([masked_candidates, add_masked])
                all_idx = torch.ones(N, dtype=torch.bool, device=device)
                all_idx[masked_idx] = False
                visible_idx = torch.nonzero(all_idx, as_tuple=False).squeeze(-1)

            visible_batch.append(patches[b, visible_idx])
            visible_indices_batch.append(visible_idx)
            masked_indices_batch.append(masked_idx)

        visible_batch = torch.stack(visible_batch)
        return visible_batch, visible_indices_batch, masked_indices_batch


def create_masking(
    mask_mode: str = "block",
    mask_ratio: float = 0.5,
    grid_size: tuple[int, int] = (8, 10),
) -> nn.Module:
    """
    Factory function to create the desired masking module.
    """
    if mask_mode == "block":
        return BlockMasking(grid_size=grid_size, mask_ratio=mask_ratio)
    return RandomPatchMasking(mask_ratio=mask_ratio)