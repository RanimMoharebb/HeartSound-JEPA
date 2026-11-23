"""
Heart Sound Downstream Classifier Model.

Combines the pretrained/frozen Audio-JEPA encoder, representation pooling,
and a classification head for Normal (0) vs Abnormal (1) prediction.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.patch_embedding import PatchEmbedding
from models.encoder import AudioJEPAEncoder
from models.pooling import get_pooling, MeanPooling


class HeartSoundClassifier(nn.Module):
    """
    Downstream Heart Sound Classifier using Audio-JEPA backbone.

    Parameters
    ----------
    patch_embedding : PatchEmbedding
        Trained patch embedding layer.
    context_encoder : AudioJEPAEncoder
        Pretrained Audio-JEPA encoder.
    num_classes : int
        Number of output classes (2: Normal vs Abnormal).
    pooling : str | nn.Module
        Pooling type ('mean', 'statistical', 'attention', 'mha').
    freeze_backbone : bool
        Whether to freeze the pretrained encoder (Linear Probe mode).
    dropout : float
        Classifier dropout probability.
    """

    def __init__(
        self,
        patch_embedding: PatchEmbedding,
        context_encoder: AudioJEPAEncoder,
        num_classes: int = 2,
        pooling: str = "statistical",
        freeze_backbone: bool = True,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.patch_embedding = patch_embedding
        self.context_encoder = context_encoder
        self.freeze_backbone = freeze_backbone

        if isinstance(pooling, str):
            self.pooling = get_pooling(pooling, context_encoder.embedding_dim)
        else:
            self.pooling = pooling

        in_features = self.pooling.output_dim

        # Classifier MLP head
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Dropout(dropout),
            nn.Linear(in_features, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

        if freeze_backbone:
            self.freeze_encoder()

    def freeze_encoder(self):
        """Freeze backbone patch embedding and context encoder."""
        for param in self.patch_embedding.parameters():
            param.requires_grad = False
        for param in self.context_encoder.parameters():
            param.requires_grad = False

    def unfreeze_encoder(self):
        """Unfreeze backbone for end-to-end fine-tuning."""
        for param in self.patch_embedding.parameters():
            param.requires_grad = True
        for param in self.context_encoder.parameters():
            param.requires_grad = True

    def extract_features(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Extract pooled representation vector from Mel spectrogram input.
        """
        patches = self.patch_embedding(mel)
        encoded = self.context_encoder(patches)
        pooled = self.pooling(encoded)
        return pooled

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        mel : torch.Tensor
            Mel spectrogram of shape (B, 1, 128, T)

        Returns
        -------
        logits : torch.Tensor
            Classification logits of shape (B, num_classes)
        """
        if self.freeze_backbone:
            with torch.no_grad():
                features = self.extract_features(mel)
        else:
            features = self.extract_features(mel)

        logits = self.classifier(features)
        return logits
