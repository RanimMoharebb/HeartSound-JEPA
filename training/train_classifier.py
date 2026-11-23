"""
Supervised Heart Sound Classifier Training & Fine-Tuning.

Trains a downstream classifier on top of the pretrained Audio-JEPA representations:
- Mode 1: Linear Probe (frozen encoder backbone)
- Mode 2: End-to-End Fine-tuning (unfrozen encoder with low LR)

Evaluates on recording-level split following baseline standards.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from datasets.heart_sound_dataset import HeartSoundDataset
from models.patch_embedding import PatchEmbedding
from models.encoder import AudioJEPAEncoder
from models.classifier import HeartSoundClassifier
from evaluation.metrics import compute_classification_metrics, format_metrics_report
from utils.config import CONFIGS
from utils.seed import set_seed
from utils.device import get_device
from utils.logger import setup_logger

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = ROOT / "checkpoints"
SPLIT_DIR = ROOT / "data" / "splits"


def load_split_dataset(split_name: str, cache: bool = True) -> tuple[HeartSoundDataset, list[str]]:
    """Load HeartSoundDataset and recording IDs for a specific split."""
    split_csv = SPLIT_DIR / f"{split_name}.csv"
    if not split_csv.exists():
        raise FileNotFoundError(f"Split file not found: {split_csv}")

    df = pd.read_csv(split_csv)
    file_paths = []
    labels = []
    recording_ids = []

    for _, row in df.iterrows():
        p = ROOT / row["file_path"] if not Path(row["file_path"]).is_absolute() else Path(row["file_path"])
        if not p.exists():
            raise FileNotFoundError(f"Audio file not found: {p}")
        file_paths.append(p)
        labels.append(int(row["label"]))
        recording_ids.append(str(row["recording_id"]))

    dataset = HeartSoundDataset(file_paths=file_paths, labels=labels, cache_preprocessed=cache)
    return dataset, recording_ids


def train_classifier(
    checkpoint_path: Optional[Path | str] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    learning_rate: Optional[float] = None,
    pooling: str = "statistical",
    freeze_backbone: bool = True,
    use_weighted_sampler: bool = True,
):
    """
    Train and evaluate downstream classifier.
    """
    logger = setup_logger("HeartSound-Classifier")
    set_seed(int(CONFIGS["dataset"]["random_seed"]))
    device = get_device()

    fine_cfg = CONFIGS["training"]["fine_tuning"]
    num_epochs = epochs or int(fine_cfg.get("epochs", 40))
    bs = batch_size or int(fine_cfg.get("batch_size", 32))
    lr = learning_rate or float(fine_cfg.get("learning_rate", 0.0001))
    weight_decay = float(fine_cfg.get("weight_decay", 0.01))

    # Resolve checkpoint
    if checkpoint_path is None:
        best_ckpt = CHECKPOINT_DIR / "jepa_best.pt"
        if best_ckpt.exists():
            ckpt_p = best_ckpt
        else:
            ckpts = sorted(CHECKPOINT_DIR.glob("jepa_epoch_*.pt"))
            if not ckpts:
                raise FileNotFoundError("No JEPA pretraining checkpoints found in checkpoints/")
            ckpt_p = ckpts[-1]
    else:
        ckpt_p = Path(checkpoint_path)

    logger.info("=" * 70)
    logger.info("DOWNSTREAM HEART SOUND CLASSIFIER TRAINING")
    logger.info("=" * 70)
    logger.info(f"Loading pretrained backbone from: {ckpt_p}")

    ckpt = torch.load(str(ckpt_p), map_location=device)
    pf, pt = ckpt["config"].get("patch_size", (16, 8))
    emb_dim = int(ckpt["config"].get("embedding_dim", 768))
    enc_layers = int(ckpt["config"].get("encoder_layers", 12))

    patch_emb = PatchEmbedding(patch_size=(pf, pt), embedding_dim=emb_dim).to(device)
    patch_emb.load_state_dict(ckpt["patch_embedding"])

    context_enc = AudioJEPAEncoder(embedding_dim=emb_dim, num_layers=enc_layers).to(device)
    context_enc.load_state_dict(ckpt["context_encoder"])

    classifier = HeartSoundClassifier(
        patch_embedding=patch_emb,
        context_encoder=context_enc,
        num_classes=2,
        pooling=pooling,
        freeze_backbone=freeze_backbone,
        dropout=0.2,
    ).to(device)

    # Datasets
    train_ds, _ = load_split_dataset("train", cache=True)
    val_ds, _ = load_split_dataset("validation", cache=True)
    test_ds, _ = load_split_dataset("test", cache=True)

    logger.info(f"Train windows: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    # Class balance sampling
    if use_weighted_sampler:
        train_labels = [train_ds.file_to_label[str(sample[0])] for sample in train_ds.samples]
        class_counts = np.bincount(train_labels)
        class_weights = 1.0 / np.maximum(class_counts, 1)
        sample_weights = [class_weights[lbl] for lbl in train_labels]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_labels), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=bs, sampler=sampler, pin_memory=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, pin_memory=True)

    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, pin_memory=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        [p for p in classifier.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

    best_val_auc = 0.0
    best_weights_path = CHECKPOINT_DIR / "classifier_best.pt"

    for epoch in range(1, num_epochs + 1):
        classifier.train()
        train_loss = 0.0

        for mels, labels in train_loader:
            mels, labels = mels.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = classifier(mels)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(classifier.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()
        train_loss /= max(1, len(train_loader))

        # Evaluate on validation
        classifier.eval()
        val_preds, val_probs, val_targets = [], [], []
        with torch.no_grad():
            for mels, labels in val_loader:
                mels = mels.to(device)
                logits = classifier(mels)
                probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                preds = torch.argmax(logits, dim=-1).cpu().numpy()
                val_probs.extend(probs)
                val_preds.extend(preds)
                val_targets.extend(labels.numpy())

        val_metrics = compute_classification_metrics(np.array(val_targets), np.array(val_preds), np.array(val_probs))
        val_auc = val_metrics["roc_auc"]
        val_acc = val_metrics["accuracy"]

        logger.info(
            f"Epoch [{epoch:02d}/{num_epochs:02d}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"Val AUC: {val_auc:.4f} | "
            f"Val F1: {val_metrics['f1_macro']:.4f}"
        )

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(classifier.state_dict(), best_weights_path)

    # Final Test Evaluation
    logger.info("=" * 70)
    logger.info("FINAL TEST SET EVALUATION")
    logger.info("=" * 70)
    if best_weights_path.exists():
        classifier.load_state_dict(torch.load(best_weights_path, map_location=device))

    classifier.eval()
    test_preds, test_probs, test_targets = [], [], []
    with torch.no_grad():
        for mels, labels in test_loader:
            mels = mels.to(device)
            logits = classifier(mels)
            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            test_probs.extend(probs)
            test_preds.extend(preds)
            test_targets.extend(labels.numpy())

    test_metrics = compute_classification_metrics(
        np.array(test_targets), np.array(test_preds), np.array(test_probs)
    )
    report_text = format_metrics_report(test_metrics, title="Downstream Classifier Test Report")
    logger.info("\n" + report_text)
    return test_metrics


if __name__ == "__main__":
    train_classifier()
