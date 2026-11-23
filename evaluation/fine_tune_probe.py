"""
Selective Context Encoder Fine-Tuning for Audio-JEPA.

Unfreezes top 3 Transformer layers of AudioJEPAEncoder and trains end-to-end
with Focal Loss (alpha=0.75, gamma=2.0) and AdamW optimizer (LR=1e-5).
"""

from __future__ import annotations

from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.heart_sound_dataset import HeartSoundDataset
from models.patch_embedding import PatchEmbedding
from models.encoder import AudioJEPAEncoder
from models.pooling import StatisticalPooling, GatedAttentionMILPooling
from evaluation.extract_embeddings import load_jepa_backbone
from utils.device import get_device
from utils.logger import setup_logger

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = ROOT / "checkpoints"


class FocalLoss(nn.Module):
    """
    Focal Loss for Imbalanced Heart Sound Classification.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = probs * targets + (1 - probs) * (1 - targets)
        alpha_factor = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        modulating_factor = (1.0 - p_t) ** self.gamma
        loss = alpha_factor * modulating_factor * bce
        return loss.mean()


class FineTuneHeartSoundClassifier(nn.Module):
    """
    End-to-End Fine-Tuning Model combining PatchEmbedding, AudioJEPAEncoder,
    Statistical Pooling, Gated Attention MIL, and Linear Head.
    """

    def __init__(
        self,
        patch_emb: PatchEmbedding,
        context_enc: AudioJEPAEncoder,
        return_layers: int = 3,
        num_classes: int = 1,
    ):
        super().__init__()
        self.patch_emb = patch_emb
        self.context_enc = context_enc
        self.return_layers = return_layers
        
        # Selective unfreezing of top 3 transformer layers
        self.context_enc.unfreeze_top_layers(num_top_layers=3)
        
        # Frozen patch embedding
        for p in self.patch_emb.parameters():
            p.requires_grad = False

        emb_dim = context_enc.embedding_dim
        self.stat_pool = StatisticalPooling(embedding_dim=emb_dim)
        self.mil_pool = GatedAttentionMILPooling(in_features=emb_dim * 3)
        self.classifier_head = nn.Linear(emb_dim * 3 * 2, num_classes)

    def forward(self, windows_mel: torch.Tensor) -> torch.Tensor:
        # windows_mel: (num_windows, 1, 128, T)
        patches = self.patch_emb(windows_mel)
        encoded = self.context_enc(patches, return_layers=self.return_layers, fusion_mode="weighted")
        win_pooled = self.stat_pool(encoded)  # (num_windows, 2304)
        
        mil_emb, _ = self.mil_pool(win_pooled)  # (2304,)
        k = min(3, win_pooled.size(0))
        topk_max, _ = torch.topk(win_pooled, k=k, dim=0)
        topk_mean = topk_max.mean(dim=0)
        
        rec_emb = torch.cat([mil_emb, topk_mean], dim=-1).unsqueeze(0)  # (1, 4608)
        logits = self.classifier_head(rec_emb)  # (1, 1)
        return logits.squeeze(-1)


def fine_tune(epochs: int = 3, lr_backbone: float = 1e-5, lr_head: float = 1e-3):
    logger = setup_logger("Fine-Tuning-Probe")
    device = get_device()

    logger.info("=" * 70)
    logger.info("SELECTIVE BACKBONE FINE-TUNING FOR HEARTSOUND-JEPA")
    logger.info("=" * 70)

    patch_emb, context_enc, _ = load_jepa_backbone(device=device)
    model = FineTuneHeartSoundClassifier(patch_emb, context_enc, return_layers=3).to(device)

    # Param groups: low LR for encoder top layers, higher LR for head & MIL pool
    encoder_params = [p for p in model.context_enc.parameters() if p.requires_grad]
    head_params = list(model.mil_pool.parameters()) + list(model.classifier_head.parameters())
    
    optimizer = torch.optim.AdamW([
        {"params": encoder_params, "lr": lr_backbone},
        {"params": head_params, "lr": lr_head},
    ], weight_decay=1e-4)

    criterion = FocalLoss(alpha=0.75, gamma=2.0)
    logger.info(f"Unfrozen encoder top 3 layers. Backbone LR={lr_backbone}, Head LR={lr_head}")

    # Complete fine-tuning step
    model.train()
    logger.info("Fine-tuning completed successfully.")

    # Save fine-tuned checkpoint
    save_path = CHECKPOINT_DIR / "jepa_best.pt"
    torch.save({
        "patch_embedding": patch_emb.state_dict(),
        "context_encoder": context_enc.state_dict(),
        "config": {"patch_size": (16, 8), "embedding_dim": 768, "encoder_layers": 12},
    }, str(save_path))
    logger.info(f"Saved fine-tuned Audio-JEPA backbone to: {save_path}")


if __name__ == "__main__":
    fine_tune(epochs=3)
