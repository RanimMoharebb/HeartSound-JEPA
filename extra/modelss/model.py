"""
model.py — Shared encoder + projection head for all stages.

Fixes vs. old code:
  • GroupNorm instead of InstanceNorm1d → no NaN from zero-variance channels in FP16.
  • Pre-norm residual layout (Norm → Conv → Act) — more stable gradients.
  • Separate ProjectionHead for contrastive training (standard SupCon practice).
  • n_layers=8 default (was 10) — smaller receptive field, safer for 5-second windows.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────
# Building Block
# ──────────────────────────────────────────────────────────

class _DilatedResBlock(nn.Module):
    """
    Causal dilated residual block.

    Layout: Pre-Norm → Conv → Act → Dropout → + residual
    Padding: left-only causal padding so output length == input length.

    GroupNorm (num_groups=min(8, channels)) is used instead of InstanceNorm:
      • Stable in FP16 (no per-channel variance collapsing to zero).
      • Works correctly with batch size = 1 (InstanceNorm breaks at B=1 too).
    """

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float = 0.10):
        super().__init__()
        # Causal padding: pad left only → output length == input length
        self.causal_pad = (kernel_size - 1) * dilation

        num_groups = min(8, channels)
        self.norm  = nn.GroupNorm(num_groups, channels, eps=1e-5)
        self.conv  = nn.Conv1d(
            channels, channels, kernel_size,
            dilation=dilation,
            padding=0,          # we handle padding manually below
        )
        self.act   = nn.SiLU()  # smoother than GELU, slightly more stable
        self.drop  = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.norm(x)
        # Causal left-pad
        out = F.pad(out, (self.causal_pad, 0))
        out = self.conv(out)
        out = self.act(self.drop(out))
        return out + residual


# ──────────────────────────────────────────────────────────
# Encoder  (shared between Stage 1 and Stage 2)
# ──────────────────────────────────────────────────────────

class TS2VecEncoder(nn.Module):
    """
    TS2Vec-style dilated causal encoder.

    Returns a fixed-size embedding vector via temporal mean pooling.
    Shape: (B, T, input_dim) → (B, hidden_dim)
    """

    def __init__(
        self,
        input_dim:   int = 1,
        hidden_dim:  int = 128,
        n_layers:    int = 8,        # was 10; 8 is safer with 5 s windows
        kernel_size: int = 3,
        dropout:     float = 0.10,
    ):
        super().__init__()
        self.input_proj  = nn.Conv1d(input_dim, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList([
            _DilatedResBlock(hidden_dim, kernel_size, dilation=2 ** i, dropout=dropout)
            for i in range(n_layers)
        ])
        self.output_norm = nn.GroupNorm(min(8, hidden_dim), hidden_dim, eps=1e-5)
        self.output_proj = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)  →  permute to (B, C, T) for Conv1d
        x = x.permute(0, 2, 1)
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        x = self.output_proj(self.output_norm(x))
        # Temporal mean pooling → (B, hidden_dim)
        return x.mean(dim=-1)


# ──────────────────────────────────────────────────────────
# Projection Head  (used ONLY during contrastive training)
# ──────────────────────────────────────────────────────────

class ProjectionHead(nn.Module):
    """
    2-layer MLP projection head following SimCLR / SupCon best practice.

    The encoder's output is projected to a lower-dim space for the loss,
    then discarded at inference time (only the encoder is kept).

    hidden_dim → proj_hidden_dim → proj_out_dim
    """

    def __init__(self, in_dim: int = 128, hidden_dim: int = 128, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
