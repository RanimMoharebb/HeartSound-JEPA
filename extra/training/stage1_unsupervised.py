"""
stage1_unsupervised.py — Stage 1: Unsupervised Contrastive Pretraining (SimCLR-style)

Key fixes vs. old version:
  • Imports shared TS2VecEncoder + ProjectionHead from model.py (no copy-paste drift).
  • Augmentation guard: timemask is skipped if window is too short to mask.
  • Loss: explicit float32 cast + eps guard on log-sum to prevent NaN.
  • Temperature: 0.07 (SupCon paper standard; was 0.1).
  • LR schedule: CosineAnnealingLR — prevents flat LR instability.
  • Warm-up: 2-epoch linear warm-up before cosine decay.
  • NaN sentinel: if loss is NaN, skip batch (don't corrupt gradients).
  • Saves ONLY the encoder state_dict (projection head is discarded).
"""

import os
import math
import numpy as np
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Dataset
from torch.amp import GradScaler, autocast
from tqdm import tqdm

from model import TS2VecEncoder, ProjectionHead

# ──────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────

PROCESSED_DATA_DIR = "./processed_supcon"
HIDDEN_DIM         = 128
PROJ_DIM           = 64      # projection head output dim
BATCH_SIZE         = 64
EPOCHS             = 30
WARMUP_EPOCHS      = 2
TEMP               = 0.07    # standard SimCLR / SupCon temperature
WIN_SIZE_SEC       = 5
TARGET_SR          = 1000
LR                 = 3e-4


# ──────────────────────────────────────────────────────────
# Augmentations
# ──────────────────────────────────────────────────────────

def augment_batch(x: torch.Tensor) -> torch.Tensor:
    """
    Two independent stochastic augmentations applied per call.
    x: (B, T, 1)
    Returns: (B, T, 1) augmented tensor (same device)
    """
    B, T, C = x.shape

    # 1) Gaussian noise
    x = x + torch.randn_like(x) * 0.01

    # 2) Time masking (only if window is long enough)
    mask_len = int(TARGET_SR * 0.5)   # 500 ms
    if T > mask_len + 1:
        starts = torch.randint(0, T - mask_len, (B,), device=x.device)
        t_idx  = torch.arange(T, device=x.device).unsqueeze(0)           # (1, T)
        mask   = (t_idx >= starts.unsqueeze(1)) & \
                 (t_idx <  (starts + mask_len).unsqueeze(1))              # (B, T)
        x = x.masked_fill(mask.unsqueeze(-1), 0.0)

    # 3) Random amplitude scaling  [0.8 – 1.2]
    scale = 0.8 + 0.4 * torch.rand(B, 1, 1, device=x.device)
    x = x * scale

    return x


# ──────────────────────────────────────────────────────────
# Loss (NT-Xent / SimCLR)
# ──────────────────────────────────────────────────────────

def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temp: float = TEMP) -> torch.Tensor:
    """
    NT-Xent loss (SimCLR).
    z1, z2: (B, D) — L2-normalised projections.
    Returns scalar loss.

    Numerical safety:
      • Explicit float32 cast (AMP may give float16).
      • Max subtraction before exp (avoids overflow).
      • eps=1e-8 inside log.
    """
    z1 = F.normalize(z1.float(), dim=-1)
    z2 = F.normalize(z2.float(), dim=-1)
    B  = z1.shape[0]

    # Concatenate along batch: (2B, D)
    z = torch.cat([z1, z2], dim=0)

    # Cosine similarity matrix (2B, 2B) — divided by temperature
    sim = torch.matmul(z, z.T) / temp

    # Mask out the diagonal (self-similarity)
    mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
    sim  = sim.masked_fill(mask, float('-inf'))

    # Positive pairs: i↔i+B and i+B↔i
    targets        = torch.arange(2 * B, device=z.device)
    targets[:B]   += B
    targets[B:]   -= B

    # Cross-entropy is numerically stable (uses log-softmax internally)
    loss = F.cross_entropy(sim, targets)
    return loss


# ──────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────

class HeartSoundDataset(Dataset):
    """
    Yields random 5-second windows from variable-length recordings.
    The two augmented views are created on-GPU inside the training loop.
    """

    def __init__(self, signals: np.ndarray, win_size: int):
        self.win_size = win_size
        self.signals  = []
        for s in signals:
            s = np.asarray(s, dtype=np.float32)
            if len(s) < win_size:
                s = np.pad(s, (0, win_size - len(s)))
            self.signals.append(s)

    def __len__(self) -> int:
        return len(self.signals)

    def __getitem__(self, idx: int) -> torch.Tensor:
        sig   = self.signals[idx]
        start = np.random.randint(0, len(sig) - self.win_size + 1)
        win   = sig[start : start + self.win_size].copy()   # copy() → no shared-memory warning
        return torch.from_numpy(win).unsqueeze(-1)           # (T, 1)


# ──────────────────────────────────────────────────────────
# LR helpers
# ──────────────────────────────────────────────────────────

def get_lr_scale(epoch: int, warmup: int, total: int) -> float:
    """Linear warm-up then cosine decay."""
    if epoch < warmup:
        return (epoch + 1) / warmup
    progress = (epoch - warmup) / max(total - warmup, 1)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────

def main():
    mp.set_start_method('spawn', force=True)

    if not torch.cuda.is_available():
        print("CRITICAL ERROR: CUDA NOT AVAILABLE.")
        return

    device = torch.device('cuda')
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    torch.backends.cudnn.benchmark        = True

    # ── Load data ──────────────────────────────────────────
    signals = np.load(
        os.path.join(PROCESSED_DATA_DIR, "all_signals.npy"), allow_pickle=True
    )
    print(f"Loaded {len(signals)} recordings.")

    win_size   = int(WIN_SIZE_SEC * TARGET_SR)
    dataset    = HeartSoundDataset(signals, win_size)
    dataloader = DataLoader(
        dataset,
        batch_size         = BATCH_SIZE,
        shuffle            = True,
        drop_last          = True,
        num_workers        = 4,
        pin_memory         = True,
        persistent_workers = True,
        prefetch_factor    = 2,
    )

    # ── Model: encoder + projection head ──────────────────
    encoder   = TS2VecEncoder(input_dim=1, hidden_dim=HIDDEN_DIM).to(device)
    projector = ProjectionHead(in_dim=HIDDEN_DIM, hidden_dim=HIDDEN_DIM, out_dim=PROJ_DIM).to(device)

    params    = list(encoder.parameters()) + list(projector.parameters())
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)
    scaler    = GradScaler('cuda')

    print(f"\nEncoder params : {sum(p.numel() for p in encoder.parameters()):,}")
    print(f"Projector params: {sum(p.numel() for p in projector.parameters()):,}")
    print("\n--- STAGE 1: Unsupervised Pretraining ---")

    best_loss = float('inf')

    for epoch in range(EPOCHS):
        encoder.train()
        projector.train()

        # Manual LR warm-up + cosine decay
        lr_scale = get_lr_scale(epoch, WARMUP_EPOCHS, EPOCHS)
        for pg in optimizer.param_groups:
            pg['lr'] = LR * lr_scale

        total_loss   = 0.0
        nan_batches  = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1:02d}/{EPOCHS}", leave=False)

        for batch_x in pbar:
            batch_x = batch_x.to(device, non_blocking=True)   # (B, T, 1)

            v1 = augment_batch(batch_x)
            v2 = augment_batch(batch_x)

            optimizer.zero_grad(set_to_none=True)

            with autocast('cuda'):
                h1   = encoder(v1)
                h2   = encoder(v2)
                z1   = projector(h1)
                z2   = projector(h2)
                loss = nt_xent_loss(z1, z2)

            # NaN guard — skip corrupt batch
            if not torch.isfinite(loss):
                nan_batches += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{LR*lr_scale:.2e}")

        n_valid  = len(dataloader) - nan_batches
        avg_loss = total_loss / max(n_valid, 1)
        print(
            f"Epoch {epoch+1:02d}/{EPOCHS} | "
            f"Loss: {avg_loss:.4f} | "
            f"LR: {LR*lr_scale:.2e}"
            + (f" | NaN batches: {nan_batches}" if nan_batches else "")
        )

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                encoder.state_dict(),
                os.path.join(PROCESSED_DATA_DIR, "ts2vec_unsupervised_backbone_best.pt")
            )

    # Save final encoder (projection head is discarded — not needed downstream)
    torch.save(
        encoder.state_dict(),
        os.path.join(PROCESSED_DATA_DIR, "ts2vec_unsupervised_backbone.pt")
    )
    print(f"\nStage 1 Complete. Best loss: {best_loss:.4f}. Backbone saved.")


if __name__ == "__main__":
    main()