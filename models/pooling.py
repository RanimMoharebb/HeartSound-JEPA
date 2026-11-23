"""
Pooling Layers for Audio-JEPA Representations.

Converts token sequences (B, N, D) from the encoder into fixed-length
window/recording vectors (B, D_out) for downstream classification.

Includes:
- MeanPooling
- StatisticalPooling (Mean + Max + Std)
- AttentionPooling
- MultiHeadAttentionPooling
- GatedAttentionMILPooling (Multiple-Instance Learning for window-level aggregation)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MeanPooling(nn.Module):
    """
    Standard temporal-spectral mean pooling across all patch tokens.
    """

    def __init__(self, embedding_dim: int = 768):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.output_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, D) -> (B, D)
        return x.mean(dim=1)


class StatisticalPooling(nn.Module):
    """
    Concatenates Mean, Max, and Standard Deviation across patch tokens.
    Produces rich representation capturing both baseline energy and peak anomalies.
    Output dim: 3 * D.
    """

    def __init__(self, embedding_dim: int = 768):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.output_dim = embedding_dim * 3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1)
        max_val = x.max(dim=1).values
        std = torch.sqrt(torch.var(x, dim=1, unbiased=False) + 1e-6)
        return torch.cat([mean, max_val, std], dim=-1)


class AttentionPooling(nn.Module):
    """
    Attentive Pooling using a learnable query vector to weigh informative patches.
    """

    def __init__(self, embedding_dim: int = 768):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.output_dim = embedding_dim
        self.attention = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.Tanh(),
            nn.Linear(embedding_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, D)
        attn_weights = self.attention(x)  # (B, N, 1)
        attn_weights = F.softmax(attn_weights, dim=1)
        pooled = (x * attn_weights).sum(dim=1)  # (B, D)
        return pooled


class MultiHeadAttentionPooling(nn.Module):
    """
    Multi-Head Attention Pooling across patch tokens.
    """

    def __init__(self, embedding_dim: int = 768, num_heads: int = 4):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.output_dim = embedding_dim
        self.mha = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        cls = self.cls_token.expand(B, -1, -1)
        out, _ = self.mha(query=cls, key=x, value=x)
        return out.squeeze(1)


class GatedAttentionMILPooling(nn.Module):
    """
    Gated Attention Multiple-Instance Learning Pooling (Ilse et al.).
    Dynamically attends to pathologically salient windows while suppressing noise.
    """

    def __init__(self, in_features: int = 2304, hidden_dim: int = 256):
        super().__init__()
        self.in_features = in_features
        self.output_dim = in_features

        self.attention_v = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.Tanh(),
        )
        self.attention_u = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.Sigmoid(),
        )
        self.attention_weights = nn.Linear(hidden_dim, 1)

    def forward(self, window_embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        window_embeddings : torch.Tensor
            Tensor of shape (num_windows, in_features) or (B, num_windows, in_features)

        Returns
        -------
        pooled : torch.Tensor
            Aggregated representation tensor
        weights : torch.Tensor
            Normalized attention weights assigned to each window
        """
        if window_embeddings.ndim == 2:
            # (num_windows, in_features)
            v = self.attention_v(window_embeddings)
            u = self.attention_u(window_embeddings)
            scores = self.attention_weights(v * u)  # (K, 1)
            weights = F.softmax(scores, dim=0)
            pooled = (window_embeddings * weights).sum(dim=0)
            return pooled, weights
        else:
            # (B, num_windows, in_features)
            v = self.attention_v(window_embeddings)
            u = self.attention_u(window_embeddings)
            scores = self.attention_weights(v * u)  # (B, K, 1)
            weights = F.softmax(scores, dim=1)
            pooled = (window_embeddings * weights).sum(dim=1)
            return pooled, weights


class SpectralSubBandPooling(nn.Module):
    """
    Decomposes patch tokens along the frequency dimension into:
    1. Low-Frequency Sub-Band (25-100 Hz): Primary valve closure dynamics (S1/S2).
    2. High-Frequency Sub-Band (100-400 Hz): Valvular murmurs, clicks, and regurgitation turbulence.
    Applies statistical pooling independently to each sub-band and concatenates.
    """

    def __init__(self, embedding_dim: int = 768):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.stat_pool = StatisticalPooling(embedding_dim)
        self.output_dim = embedding_dim * 6  # 3 stats * 2 sub-bands

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, D)
        N = x.shape[1]
        mid = max(1, N // 2)
        low_band = x[:, :mid, :]
        high_band = x[:, mid:, :]
        
        low_pooled = self.stat_pool(low_band)   # (B, 3*D)
        high_pooled = self.stat_pool(high_band) # (B, 3*D)
        return torch.cat([low_pooled, high_pooled], dim=-1)


class CrossBandAttentionPooling(nn.Module):
    """
    Multi-Head Cross-Band Attention Pooling with Acoustic SNR Noise Gating.
    1. Splits patch tokens into Low-Frequency (25-100Hz) and High-Frequency (100-400Hz) sub-bands.
    2. 4-Head Multi-Head Cross-Attention: High-Frequency murmur tokens cross-attend Low-Frequency S1/S2 cardiac cycle tokens.
    3. Acoustic SNR Noise Gate: Suppresses non-cardiac friction noise when S1/S2 energy is absent.
    """

    def __init__(self, embedding_dim: int = 768, num_heads: int = 4):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.stat_pool = StatisticalPooling(embedding_dim)

        self.mha = nn.MultiheadAttention(embed_dim=embedding_dim, num_heads=num_heads, batch_first=True)
        self.out_proj = nn.Linear(embedding_dim, embedding_dim)

        # Output dimension: Low-Band (3*D) + Cross-Attended High-Band (3*D) = 6 * D
        self.output_dim = embedding_dim * 6

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, D)
        B, N, D = x.shape
        mid = max(1, N // 2)
        low_band = x[:, :mid, :]   # S1/S2 tokens (25-100Hz)
        high_band = x[:, mid:, :] # Murmur/noise tokens (100-400Hz)

        # Statistical pooling of Low-Band (S1/S2)
        low_pooled = self.stat_pool(low_band)  # (B, 3*D)

        # Multi-Head Cross-Band Attention: High-Band queries Low-Band keys & values
        cross_attended, _ = self.mha(query=high_band, key=low_band, value=low_band)
        cross_attended_proj = self.out_proj(cross_attended) + high_band  # Residual connection

        # Acoustic SNR Noise Gate: Compute ratio of low-frequency power to total energy
        low_power = torch.norm(low_band, dim=-1, keepdim=True).mean(dim=1, keepdim=True)  # (B, 1, 1)
        high_power = torch.norm(high_band, dim=-1, keepdim=True).mean(dim=1, keepdim=True)
        snr_gate = torch.sigmoid((low_power / (high_power + 1e-6)) - 0.5)

        gated_high_band = cross_attended_proj * snr_gate
        high_pooled = self.stat_pool(gated_high_band)  # (B, 3*D)

        return torch.cat([low_pooled, high_pooled], dim=-1)



def get_pooling(pooling_type: str = "mean", embedding_dim: int = 768) -> nn.Module:
    """
    Factory for representation pooling layers.
    """
    pooling_type = pooling_type.lower()
    if pooling_type == "mean":
        return MeanPooling(embedding_dim)
    elif pooling_type in ("statistical", "stats"):
        return StatisticalPooling(embedding_dim)
    elif pooling_type in ("subband", "spectral"):
        return SpectralSubBandPooling(embedding_dim)
    elif pooling_type in ("crossband", "cross_band", "snr"):
        return CrossBandAttentionPooling(embedding_dim)
    elif pooling_type in ("attention", "attn"):
        return AttentionPooling(embedding_dim)
    elif pooling_type in ("mha", "multihead"):
        return MultiHeadAttentionPooling(embedding_dim)
    elif pooling_type in ("mil", "gated_mil"):
        return GatedAttentionMILPooling(in_features=embedding_dim)
    else:
        raise ValueError(f"Unknown pooling type: {pooling_type}")
