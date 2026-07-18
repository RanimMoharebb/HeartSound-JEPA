"""
run_supcon.py — Stage 2: Supervised Contrastive Fine-tuning

Key fixes vs. old version:
  • Imports shared TS2VecEncoder + ProjectionHead from model.py.
  • SupCon loss: explicit float32, '-inf' diagonal mask (not -1e4), eps guard.
  • Temperature: 0.07 (standard; was 0.1).
  • Augmentation: guard against mask_len >= T (was crashing).
  • Projection head: loss is computed on projected embeddings (not raw encoder output).
  • LR schedule: linear warm-up + cosine decay (was flat LR).
  • NaN sentinel: skips corrupt batches cleanly.
  • Saves ONLY the encoder for Stage 3 — projection head is discarded.
"""

import os
import math
import numpy as np
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from torch.amp import GradScaler, autocast
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from model import TS2VecEncoder, ProjectionHead

# ──────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────

PROCESSED_DATA_DIR = "./processed_supcon"
HIDDEN_DIM         = 128
PROJ_DIM           = 64
BATCH_SIZE         = 16
EPOCHS             = 30
WARMUP_EPOCHS      = 2
TEMP               = 0.07    # standard SupCon temperature
WIN_SIZE_SEC       = 5
HOP_SIZE_SEC       = 2.5
TARGET_SR          = 1000
LR                 = 3e-4


# ──────────────────────────────────────────────────────────
# Augmentations
# ──────────────────────────────────────────────────────────

def augment_view1(x: torch.Tensor, noise_level: float = 0.01) -> torch.Tensor:
    """Additive Gaussian noise."""
    return x + torch.randn_like(x) * noise_level


def augment_view2(x: torch.Tensor, mask_ms: int = 500) -> torch.Tensor:
    """
    Time masking.
    Guard: only applies if the window is strictly longer than mask_len.
    """
    B, T, C  = x.shape
    mask_len = int(TARGET_SR * (mask_ms / 1000.0))
    if T <= mask_len:
        return x                                           # window too short — skip mask
    starts = torch.randint(0, T - mask_len, (B,), device=x.device)
    t_idx  = torch.arange(T, device=x.device).unsqueeze(0)
    mask   = (t_idx >= starts.unsqueeze(1)) & \
             (t_idx <  (starts + mask_len).unsqueeze(1))
    return x.masked_fill(mask.unsqueeze(-1), 0.0)


# ──────────────────────────────────────────────────────────
# SupCon Loss
# ──────────────────────────────────────────────────────────

def supcon_loss(z: torch.Tensor, labels: torch.Tensor, temp: float = TEMP) -> torch.Tensor:
    """
    Supervised Contrastive Loss (Khosla et al., 2020).

    z      : (N, D) — L2-normalised projections (already normalised before call).
    labels : (N,)   — integer class labels.

    Numerical safety:
      • Explicit float32 cast (z may be float16 from AMP).
      • Diagonal masked to -inf (not -1e4) so exp → exactly 0.
      • log denominator clamped with eps=1e-8 to avoid log(0).
      • Samples with no positives are excluded from the mean (not forced to 0).
    """
    z      = F.normalize(z.float(), dim=-1)
    device = z.device
    N      = z.shape[0]

    # Cosine similarity matrix scaled by temperature
    sim = torch.matmul(z, z.T) / temp                      # (N, N)

    # Exclude self-similarity
    diag_mask = torch.eye(N, dtype=torch.bool, device=device)
    sim = sim.masked_fill(diag_mask, float('-inf'))

    # Positive pair mask (same label, excluding self)
    labels   = labels.view(-1, 1)
    pos_mask = torch.eq(labels, labels.T).float()           # (N, N)
    pos_mask = pos_mask.masked_fill(diag_mask, 0.0)

    # Log-sum-exp over all non-self pairs (denominator)
    # Use the numerically stable log-softmax trick
    log_prob = F.log_softmax(sim, dim=1)                    # handles -inf correctly

    # Mean log-prob over positive pairs per anchor
    num_pos = pos_mask.sum(dim=1)                           # (N,)
    has_pos = num_pos > 0                                   # anchors that have ≥1 positive

    if not has_pos.any():
        # Degenerate batch — all samples are a different class (shouldn't happen with
        # WeightedRandomSampler, but guard just in case)
        return torch.tensor(0.0, device=device, requires_grad=True)

    per_anchor_loss = -(pos_mask * log_prob).sum(dim=1)
    # has_pos check already filters, but we add eps to be safe against precision drift
    per_anchor_loss = per_anchor_loss[has_pos] / (num_pos[has_pos] + 1e-8)
    return per_anchor_loss.mean()


# ──────────────────────────────────────────────────────────
# Sliding Window Segmentation
# ──────────────────────────────────────────────────────────

def _slice_windows(x: np.ndarray, label: int, win_size: int, hop_size: int):
    if len(x) < win_size:
        x = np.pad(x, (0, win_size - len(x)))
        return np.array([x]), np.array([label])
    windows, lbls = [], []
    for start in range(0, len(x) - win_size + 1, hop_size):
        windows.append(x[start : start + win_size])
        lbls.append(label)
    return np.array(windows), np.array(lbls)


def window_split(signals: np.ndarray, labels: np.ndarray, win_size: int, hop_size: int):
    all_w, all_l = [], []
    for sig, lbl in zip(signals, labels):
        w, l = _slice_windows(sig, int(lbl), win_size, hop_size)
        all_w.append(w)
        all_l.append(l)
    return np.vstack(all_w), np.hstack(all_l)


# ──────────────────────────────────────────────────────────
# LR helpers
# ──────────────────────────────────────────────────────────

def get_lr_scale(epoch: int, warmup: int, total: int) -> float:
    if epoch < warmup:
        return (epoch + 1) / warmup
    progress = (epoch - warmup) / max(total - warmup, 1)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


# ──────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────

def train_supcon(
    encoder:    TS2VecEncoder,
    projector:  ProjectionHead,
    dataloader: DataLoader,
    device:     torch.device,
) -> None:
    params    = list(encoder.parameters()) + list(projector.parameters())
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)
    scaler    = GradScaler('cuda')

    best_loss = float('inf')

    for epoch in range(EPOCHS):
        encoder.train()
        projector.train()

        lr_scale = get_lr_scale(epoch, WARMUP_EPOCHS, EPOCHS)
        for pg in optimizer.param_groups:
            pg['lr'] = LR * lr_scale

        epoch_loss  = 0.0
        nan_batches = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1:02d}/{EPOCHS}", leave=False)

        for batch_x, batch_y in pbar:
            batch_x = batch_x.to(device, non_blocking=True)   # (B, T, 1)
            batch_y = batch_y.to(device, non_blocking=True)   # (B,)

            v1 = augment_view1(batch_x)
            v2 = augment_view2(batch_x)

            # Concatenate both views → (2B, T, 1) — single forward pass
            views  = torch.cat([v1, v2], dim=0)
            labels = torch.cat([batch_y, batch_y], dim=0)

            optimizer.zero_grad(set_to_none=True)

            # Safe warm-up: use float32 for the first 50 batches of Epoch 1 to stabilize the new head
            use_amp = (epoch > 0) or (pbar.n > 50)

            with autocast('cuda', enabled=use_amp):
                h    = encoder(views)
                z    = projector(h)
                loss = supcon_loss(z, labels)

            # NaN guard
            if not torch.isfinite(loss):
                nan_batches += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{LR*lr_scale:.2e}")

        n_valid  = len(dataloader) - nan_batches
        avg_loss = epoch_loss / max(n_valid, 1)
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
                os.path.join(PROCESSED_DATA_DIR, "ts2vec_supcon_best.pt")
            )

    print(f"\nBest SupCon loss: {best_loss:.4f}")


# ──────────────────────────────────────────────────────────
# Embedding extraction
# ──────────────────────────────────────────────────────────

@torch.no_grad()
def get_embeddings(
    encoder:    TS2VecEncoder,
    dataloader: DataLoader,
    device:     torch.device,
):
    encoder.eval()
    all_embs, all_labels = [], []
    for batch_x, batch_y in dataloader:
        batch_x = batch_x.to(device, non_blocking=True)
        with autocast('cuda'):
            # Raw encoder output (NOT projected) — richer for downstream tasks
            h = encoder(batch_x)
        all_embs.append(h.cpu().float().numpy())
        all_labels.append(batch_y.numpy())
    return np.concatenate(all_embs), np.concatenate(all_labels)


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

    # ── Load processed recordings ──────────────────────────
    signals = np.load(os.path.join(PROCESSED_DATA_DIR, "all_signals.npy"), allow_pickle=True)
    labels  = np.load(os.path.join(PROCESSED_DATA_DIR, "all_labels.npy"))

    # ── NaN/Inf Cleanse (Critical for medical data) ──
    valid_mask = np.array([np.all(np.isfinite(s)) for s in signals])
    if not np.all(valid_mask):
        print(f"Warning: Found {np.sum(~valid_mask)} recordings with NaN/Inf values. Removing them...")
        signals = signals[valid_mask]
        labels  = labels[valid_mask]
    # ── Recording-level train/test split (no window-level leakage) ─
    rec_idx = np.arange(len(signals))
    train_idx, test_idx = train_test_split(
        rec_idx, test_size=0.2, random_state=42, stratify=labels
    )

    win_size = int(WIN_SIZE_SEC * TARGET_SR)
    hop_size = int(HOP_SIZE_SEC * TARGET_SR)

    train_wins, train_lbls = window_split(
        signals[train_idx], labels[train_idx], win_size, hop_size
    )
    test_wins, test_lbls = window_split(
        signals[test_idx],  labels[test_idx],  win_size, hop_size
    )

    print(f"Train windows : {len(train_wins):,}  |  Test windows: {len(test_wins):,}")
    print(
        f"Train balance — Normal: {(train_lbls==0).sum():,} "
        f"| Abnormal: {(train_lbls==1).sum():,}"
    )

    # ── Weighted sampler (class imbalance) ────────────────
    train_counts   = np.bincount(train_lbls)
    sample_weights = (1.0 / train_counts)[train_lbls]
    sampler = WeightedRandomSampler(
        sample_weights, num_samples=len(train_lbls), replacement=True
    )

    # Shape: (N, T, 1)
    x_train = torch.tensor(train_wins[:, :, None].astype(np.float32))
    y_train = torch.tensor(train_lbls.astype(np.int64))
    train_dataset = TensorDataset(x_train, y_train)

    train_loader = DataLoader(
        train_dataset,
        batch_size         = BATCH_SIZE,
        sampler            = sampler,
        drop_last          = True,
        num_workers        = 4,
        pin_memory         = True,
        persistent_workers = True,
        prefetch_factor    = 2,
    )

    # ── Build model ───────────────────────────────────────
    encoder   = TS2VecEncoder(input_dim=1, hidden_dim=HIDDEN_DIM).to(device)
    projector = ProjectionHead(in_dim=HIDDEN_DIM, hidden_dim=HIDDEN_DIM, out_dim=PROJ_DIM).to(device)

    # Prefer 'best' weights if they exist, otherwise fallback to final
    best_path = os.path.join(PROCESSED_DATA_DIR, "ts2vec_unsupervised_backbone_best.pt")
    backbone_path = best_path if os.path.exists(best_path) else \
                    os.path.join(PROCESSED_DATA_DIR, "ts2vec_unsupervised_backbone.pt")

    if os.path.exists(backbone_path):
        print(f"Loading pretrained backbone from {backbone_path} ...")
        state = torch.load(backbone_path, map_location=device, weights_only=True)
        
        # ── Weight Integrity Check ──
        has_nan = False
        for k, v in state.items():
            if torch.any(torch.isnan(v)):
                print(f"CRITICAL ERROR: Weight '{k}' in backbone contains NaNs!")
                has_nan = True
        if has_nan:
            print("The backbone file is corrupted with NaNs. You must re-run Stage 1.")
            return

        missing, unexpected = encoder.load_state_dict(state, strict=False)
        if missing:
            print(f"  Missing keys  : {missing}")
        if unexpected:
            print(f"  Unexpected keys: {unexpected}")
    else:
        print("Warning: No pretrained backbone found — training encoder from scratch.")

    print(f"\nEncoder params  : {sum(p.numel() for p in encoder.parameters()):,}")
    print(f"Projector params: {sum(p.numel() for p in projector.parameters()):,}")

    print("\n--- STAGE 2: Supervised SupCon Fine-tuning ---")
    train_supcon(encoder, projector, train_loader, device)

    # Save fine-tuned encoder (projection head is discarded)
    torch.save(
        encoder.state_dict(),
        os.path.join(PROCESSED_DATA_DIR, "ts2vec_supcon_final.pt")
    )
    print("Fine-tuned encoder saved → ts2vec_supcon_final.pt")

    # ── Extract embeddings for Stage 3 ───────────────────
    print("\nExtracting embeddings...")

    train_eval_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=4,
        pin_memory=True, persistent_workers=True,
    )
    test_dataset  = TensorDataset(
        torch.tensor(test_wins[:, :, None].astype(np.float32)),
        torch.tensor(test_lbls.astype(np.int64)),
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=4,
        pin_memory=True, persistent_workers=True,
    )

    train_embs, train_emb_lbls = get_embeddings(encoder, train_eval_loader, device)
    test_embs,  test_emb_lbls  = get_embeddings(encoder, test_loader,  device)

    np.save(os.path.join(PROCESSED_DATA_DIR, "train_embeddings.npy"), train_embs)
    np.save(os.path.join(PROCESSED_DATA_DIR, "train_labels.npy"),     train_emb_lbls)
    np.save(os.path.join(PROCESSED_DATA_DIR, "test_embeddings.npy"),  test_embs)
    np.save(os.path.join(PROCESSED_DATA_DIR, "test_labels.npy"),      test_emb_lbls)

    print(f"Embeddings shape — train: {train_embs.shape} | test: {test_embs.shape}")
    print("\nStage 2 Complete.")


if __name__ == '__main__':
    main()