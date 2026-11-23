"""
Audio-JEPA Pretraining Pipeline
===============================

Self-supervised representation learning for heart sound PCG recordings.
Implements:
- 2D Rectangular Patch Embedding with spatial-temporal positional encodings
- Multi-Block / Random Masking
- Context Transformer Encoder
- EMA Target Encoder with cosine momentum schedule
- Transformer Predictor with target positional embedding injection
- Latent Prediction Loss (Smooth L1 / MSE / Cosine)
- Cosine LR schedule with linear warmup
- Mixed Precision (AMP) & Gradient Clipping
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional
import pandas as pd
import torch
from torch.utils.data import DataLoader

from datasets.heart_sound_dataset import HeartSoundDataset
from models.patch_embedding import PatchEmbedding
from models.encoder import AudioJEPAEncoder
from models.target_encoder import AudioJEPATargetEncoder
from models.predictor import AudioJEPAPredictor
from models.masking import create_masking
from training.losses import jepa_loss
from training.ema import copy_encoder_to_target, update_ema, freeze_encoder
from utils.config import CONFIGS
from utils.seed import set_seed
from utils.device import get_device, get_gpu_memory_info
from utils.logger import setup_logger

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = ROOT / "checkpoints"


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.05,
):
    """Create cosine learning rate scheduler with linear warmup."""
    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def get_ema_decay(step: int, total_steps: int, start_decay: float = 0.996, end_decay: float = 1.0) -> float:
    """Cosine schedule for EMA momentum."""
    return end_decay - (end_decay - start_decay) * 0.5 * (1.0 + math.cos(math.pi * step / max(1, total_steps)))


def load_training_recordings(split_csv: Path | str | None = None) -> list[Path]:
    """Load recording file paths from the training split."""
    if split_csv is None:
        split_path = ROOT / "data" / "splits" / "train.csv"
    else:
        split_path = Path(split_csv)

    if not split_path.exists():
        raise FileNotFoundError(f"Training split file not found: {split_path}")

    df = pd.read_csv(split_path)
    files = []
    for rel_p in df["file_path"]:
        p = ROOT / rel_p if not Path(rel_p).is_absolute() else Path(rel_p)
        if not p.exists():
            raise FileNotFoundError(f"Audio file not found: {p}")
        files.append(p)
    return files


def pretrain_jepa(
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    learning_rate: Optional[float] = None,
    checkpoint_dir: Optional[Path] = None,
    save_every: Optional[int] = None,
    num_workers: int = 0,
):
    """
    Execute Audio-JEPA self-supervised pretraining loop.
    """
    logger = setup_logger("AudioJEPA-Pretrain")
    set_seed(int(CONFIGS["dataset"]["random_seed"]))
    device = get_device()

    ckpt_dir = Path(checkpoint_dir) if checkpoint_dir else CHECKPOINT_DIR
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Configuration values
    model_cfg = CONFIGS["model"]
    train_cfg = CONFIGS["training"]["pretraining"]

    num_epochs = epochs or int(train_cfg["epochs"])
    bs = batch_size or int(train_cfg["batch_size"])
    lr = learning_rate or float(train_cfg["learning_rate"])
    weight_decay = float(train_cfg.get("weight_decay", 0.05))
    warmup_epochs = int(train_cfg.get("warmup_epochs", 3))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    loss_type = str(train_cfg.get("loss_type", "smooth_l1"))
    save_freq = save_every or int(CONFIGS["training"]["checkpoint"]["save_every"])

    emb_dim = int(model_cfg["encoder"]["embedding_dim"])
    enc_layers = int(model_cfg["encoder"]["num_layers"])
    enc_heads = int(model_cfg["encoder"].get("num_heads", 12))
    enc_dropout = float(model_cfg["encoder"]["dropout"])

    pred_dim = int(model_cfg["predictor"]["hidden_dim"])
    pred_layers = int(model_cfg["predictor"]["num_layers"])
    pred_heads = int(model_cfg["predictor"].get("num_heads", 8))
    pred_dropout = float(model_cfg["predictor"].get("dropout", 0.1))

    ema_start = float(model_cfg["ema"]["decay"])
    ema_end = float(model_cfg["ema"].get("decay_end", 1.0))

    pf = int(model_cfg["masking"].get("patch_size_freq", 16))
    pt = int(model_cfg["masking"].get("patch_size_time", 8))
    mask_ratio = float(model_cfg["masking"]["mask_ratio"])
    mask_mode = str(model_cfg["masking"].get("mask_mode", "block"))

    logger.info("=" * 70)
    logger.info("AUDIO-JEPA SELF-SUPERVISED PRETRAINING")
    logger.info("=" * 70)
    logger.info(f"Device: {device}")
    if torch.cuda.is_available():
        alloc, res, total = get_gpu_memory_info()
        logger.info(f"GPU: {torch.cuda.get_device_name(0)} ({total:.2f} GB total)")

    # Data loading
    files = load_training_recordings()
    logger.info(f"Loaded {len(files)} training recordings.")

    dataset = HeartSoundDataset(files, cache_preprocessed=True)
    logger.info(f"Total training windows: {len(dataset)}")

    loader = DataLoader(
        dataset,
        batch_size=bs,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    logger.info(f"Batches per epoch: {len(loader)} (Batch size: {bs})")

    # Instantiate models
    patch_emb = PatchEmbedding(
        patch_size=(pf, pt),
        embedding_dim=emb_dim,
        max_patches=256,
    ).to(device)

    context_enc = AudioJEPAEncoder(
        embedding_dim=emb_dim,
        num_layers=enc_layers,
        num_heads=enc_heads,
        dropout=enc_dropout,
    ).to(device)

    target_enc = AudioJEPATargetEncoder(
        embedding_dim=emb_dim,
        num_layers=enc_layers,
        num_heads=enc_heads,
        dropout=enc_dropout,
    ).to(device)

    predictor = AudioJEPAPredictor(
        embedding_dim=emb_dim,
        hidden_dim=pred_dim,
        num_layers=pred_layers,
        num_heads=pred_heads,
        dropout=pred_dropout,
        max_patches=256,
    ).to(device)

    copy_encoder_to_target(target_enc, context_enc)
    freeze_encoder(target_enc)
    target_enc.eval()

    masking_module = create_masking(
        mask_mode=mask_mode,
        mask_ratio=mask_ratio,
        grid_size=(128 // pf, 80 // pt),
    )

    # Optimizer & Scheduler
    trainable_params = (
        list(patch_emb.parameters())
        + list(context_enc.parameters())
        + list(predictor.parameters())
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    total_steps = len(loader) * num_epochs
    warmup_steps = len(loader) * warmup_epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    patch_emb.train()
    context_enc.train()
    predictor.train()

    global_step = 0
    best_loss = float("inf")

    logger.info("Starting training loop...")
    for epoch in range(1, num_epochs + 1):
        epoch_loss = 0.0
        epoch_steps = 0

        for mel_batch in loader:
            if isinstance(mel_batch, (list, tuple)):
                mel_batch = mel_batch[0]

            mel_batch = mel_batch.to(device, non_blocking=True)
            current_ema = get_ema_decay(global_step, total_steps, ema_start, ema_end)

            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                # 1. Patch projection & positional encoding
                patches = patch_emb(mel_batch)
                B, N, D = patches.shape

                # 2. Masking
                vis_patches, vis_idx, msk_idx = masking_module(patches)

                # 3. Context encoder on visible patches
                context_out = context_enc(vis_patches)

                # 4. Target representations from EMA encoder on full sequence
                with torch.no_grad():
                    target_out = target_enc(patches)

                # Extract masked targets
                masked_targets = []
                for b in range(B):
                    masked_targets.append(target_out[b, msk_idx[b]])
                masked_targets = torch.stack(masked_targets) if all(
                    t.shape[0] == masked_targets[0].shape[0] for t in masked_targets
                ) else torch.cat(masked_targets, dim=0)

                # 5. Latent predictions for masked patches
                predictions = predictor(context_out, vis_idx, msk_idx, num_patches=N)

                # 6. JEPA loss
                loss = jepa_loss(predictions, masked_targets, loss_type=loss_type)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()

            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip)

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            # Update target encoder via EMA
            update_ema(target_enc, context_enc, decay=current_ema)

            loss_val = loss.item()
            epoch_loss += loss_val
            epoch_steps += 1
            global_step += 1

            if global_step % 25 == 0 or epoch_steps == 1:
                cur_lr = scheduler.get_last_lr()[0]
                logger.info(
                    f"Epoch [{epoch:03d}/{num_epochs:03d}] | "
                    f"Step [{epoch_steps:04d}/{len(loader):04d}] | "
                    f"Loss: {loss_val:.6f} | "
                    f"LR: {cur_lr:.6e} | "
                    f"EMA: {current_ema:.5f}"
                )

        avg_loss = epoch_loss / max(1, epoch_steps)
        logger.info(f"--> Epoch {epoch:03d} Completed | Average Loss: {avg_loss:.6f}")

        # Checkpoint saving
        if epoch % save_freq == 0 or epoch == num_epochs:
            ckpt_file = ckpt_dir / f"jepa_epoch_{epoch:03d}.pt"
            state = {
                "epoch": epoch,
                "global_step": global_step,
                "loss": avg_loss,
                "patch_embedding": patch_emb.state_dict(),
                "context_encoder": context_enc.state_dict(),
                "target_encoder": target_enc.state_dict(),
                "predictor": predictor.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": {
                    "embedding_dim": emb_dim,
                    "encoder_layers": enc_layers,
                    "predictor_hidden_dim": pred_dim,
                    "patch_size": (pf, pt),
                },
            }
            torch.save(state, ckpt_file)
            logger.info(f"Saved checkpoint: {ckpt_file}")

            if avg_loss < best_loss:
                best_loss = avg_loss
                best_file = ckpt_dir / "jepa_best.pt"
                torch.save(state, best_file)
                logger.info(f"Updated best checkpoint: {best_file}")

    logger.info("=" * 70)
    logger.info(f"AUDIO-JEPA PRETRAINING FINISHED | Best Loss: {best_loss:.6f}")
    logger.info("=" * 70)


if __name__ == "__main__":
    pretrain_jepa()