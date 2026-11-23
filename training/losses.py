"""
Loss Functions for Audio-JEPA Pretraining and Downstream Classification.

Includes:
- jepa_loss: Smooth-L1, MSE, Cosine, or L1 loss in latent representation space
- FocalLoss: Standard Focal Loss for class imbalance
- AsymmetricFocalLoss: Asymmetric Loss with margin clipping to eliminate False Negatives
- OHEMLoss: Online Hard Example Mining loss
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def jepa_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    loss_type: str = "smooth_l1",
    beta: float = 1.0,
) -> torch.Tensor:
    """
    Computes loss between predicted representations and target representations.
    """
    loss_type = loss_type.lower()
    if loss_type in ("smooth_l1", "smoothl1", "huber"):
        return F.smooth_l1_loss(predictions, targets, beta=beta)
    elif loss_type == "mse":
        return F.mse_loss(predictions, targets)
    elif loss_type == "l1":
        return F.l1_loss(predictions, targets)
    elif loss_type == "cosine":
        pred_norm = F.normalize(predictions, dim=-1)
        tgt_norm = F.normalize(targets, dim=-1)
        return (1.0 - (pred_norm * tgt_norm).sum(dim=-1)).mean()
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(self, alpha: float | list[float] = 0.25, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if isinstance(alpha, (float, int)):
            self.alpha = torch.tensor([1.0 - float(alpha), float(alpha)])
        elif isinstance(alpha, (list, tuple)):
            self.alpha = torch.tensor(alpha, dtype=torch.float32)
        else:
            self.alpha = alpha

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)

        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            at = self.alpha[targets]
            focal_loss = at * ((1.0 - pt) ** self.gamma) * ce_loss
        else:
            focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class AsymmetricFocalLoss(nn.Module):
    """
    Asymmetric Loss for imbalanced heart sound classification with hard margin clipping.
    Dramatically suppresses easy normal gradients while boosting hard abnormal signals.
    """

    def __init__(
        self,
        gamma_neg: float = 3.0,
        gamma_pos: float = 1.0,
        clip_margin: float = 0.05,
        eps: float = 1e-8,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip_margin = clip_margin
        self.eps = eps
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=-1)
        p_abn = probs[:, 1].clamp(min=self.eps, max=1.0 - self.eps)
        p_norm = probs[:, 0].clamp(min=self.eps, max=1.0 - self.eps)

        y_abn = targets.float()
        y_norm = 1.0 - y_abn

        # Positive loss (abnormal class: low gamma keeps gradients active)
        loss_pos = -y_abn * ((1.0 - p_abn) ** self.gamma_pos) * torch.log(p_abn)

        # Negative loss (normal class: margin clipping & high gamma suppresses easy normals)
        if self.clip_margin > 0:
            p_norm_shifted = (p_norm + self.clip_margin).clamp(max=1.0)
        else:
            p_norm_shifted = p_norm
        loss_neg = -y_norm * ((1.0 - p_norm_shifted) ** self.gamma_neg) * torch.log(p_norm.clamp(min=self.eps))

        total_loss = loss_pos + loss_neg
        if self.reduction == "mean":
            return total_loss.mean()
        elif self.reduction == "sum":
            return total_loss.sum()
        return total_loss


def ohem_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    keep_ratio: float = 0.60,
    criterion: nn.Module | None = None,
) -> torch.Tensor:
    """
    Online Hard Example Mining (OHEM) loss wrapper.
    """
    if criterion is not None:
        losses = criterion(logits, targets)
        if losses.ndim == 0:
            return losses
    else:
        losses = F.cross_entropy(logits, targets, reduction="none")

    k = max(1, int(losses.size(0) * keep_ratio))
    top_losses, _ = torch.topk(losses, k)
    return top_losses.mean()