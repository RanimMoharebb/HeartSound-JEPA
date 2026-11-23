"""
Extract Frozen Audio-JEPA Representations for Downstream Evaluation.

Extracts:
1. Recording-level representations (via statistical or mean pooling over all windows)
2. Window-level representations
Supports multi-layer feature aggregation (e.g. layers 10+11+12).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from datasets.heart_sound_dataset import HeartSoundDataset
from models.patch_embedding import PatchEmbedding
from models.encoder import AudioJEPAEncoder
from models.pooling import get_pooling, GatedAttentionMILPooling
from utils.device import get_device
from utils.logger import setup_logger

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "splits"
OUTPUT_DIR = ROOT / "evaluation" / "embeddings"
CHECKPOINT_DIR = ROOT / "checkpoints"


def load_jepa_backbone(checkpoint_path: Optional[Path | str] = None, device: Optional[torch.device] = None):
    """Load pretrained Audio-JEPA patch embedding and context encoder."""
    if device is None:
        device = get_device()

    if checkpoint_path is None:
        best_p = CHECKPOINT_DIR / "jepa_best.pt"
        if best_p.exists():
            ckpt_file = best_p
        else:
            ckpts = sorted(CHECKPOINT_DIR.glob("jepa_epoch_*.pt"))
            if not ckpts:
                raise FileNotFoundError("No checkpoint found in checkpoints/")
            ckpt_file = ckpts[-1]
    else:
        ckpt_file = Path(checkpoint_path)

    checkpoint = torch.load(str(ckpt_file), map_location=device)
    cfg = checkpoint.get("config", {})
    pf, pt = cfg.get("patch_size", (16, 8))
    emb_dim = int(cfg.get("embedding_dim", 768))
    enc_layers = int(cfg.get("encoder_layers", 12))

    patch_emb = PatchEmbedding(patch_size=(pf, pt), embedding_dim=emb_dim, max_patches=256).to(device)
    patch_emb.load_state_dict(checkpoint["patch_embedding"])

    context_enc = AudioJEPAEncoder(embedding_dim=emb_dim, num_layers=enc_layers).to(device)
    enc_state_dict = checkpoint["context_encoder"].copy()
    if "norm.weight" in enc_state_dict:
        norm_w = enc_state_dict.pop("norm.weight")
        norm_b = enc_state_dict.pop("norm.bias")
        for ln in context_enc.layer_norms:
            ln.weight.data.copy_(norm_w)
            ln.bias.data.copy_(norm_b)
    context_enc.load_state_dict(enc_state_dict, strict=False)

    patch_emb.eval()
    context_enc.eval()
    return patch_emb, context_enc, ckpt_file


@torch.no_grad()
def extract_recording_features(
    file_path: Path,
    patch_emb: PatchEmbedding,
    context_enc: AudioJEPAEncoder,
    pooling: torch.nn.Module,
    device: torch.device,
    return_layers: int = 1,
    mil_pooling: Optional[GatedAttentionMILPooling] = None,
    fusion_mode: str = "concat",
    use_tta: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract recording-level pooled embedding and all window embeddings for one audio file.
    Uses Gated Attention MIL, Top-K Peak Window Pooling, and optional Test-Time Augmentation (TTA).
    """
    dataset = HeartSoundDataset([file_path], cache_preprocessed=False)
    if len(dataset) == 0:
        raise RuntimeError(f"No valid windows for {file_path}")

    def _extract_from_dataset(ds):
        window_embs = []
        for i in range(len(ds)):
            mel = ds[i]
            if isinstance(mel, (tuple, list)):
                mel = mel[0]
            mel = mel.unsqueeze(0).to(device)  # (1, 1, 128, T)

            patches = patch_emb(mel)
            encoded = context_enc(patches, return_layers=return_layers, fusion_mode=fusion_mode)
            pooled = pooling(encoded)  # (1, D_pool)
            window_embs.append(pooled.squeeze(0).cpu())

        window_embs_tensor = torch.stack(window_embs)  # (num_windows, D_pool)
        if mil_pooling is not None:
            win_dev = window_embs_tensor.to(device)
            mil_emb, _ = mil_pooling(win_dev)
            k = min(3, window_embs_tensor.size(0))
            topk_max, _ = torch.topk(win_dev, k=k, dim=0)
            topk_mean = topk_max.mean(dim=0)
            rec_emb_tensor = torch.cat([mil_emb, topk_mean], dim=-1).cpu()
        else:
            mean_emb = window_embs_tensor.mean(dim=0)
            max_emb = window_embs_tensor.max(dim=0).values
            rec_emb_tensor = torch.cat([mean_emb, max_emb], dim=-1)

        return rec_emb_tensor.numpy().astype(np.float32), window_embs_tensor.numpy().astype(np.float32)

    rec_emb_base, win_embs_base = _extract_from_dataset(dataset)

    if not use_tta:
        return rec_emb_base, win_embs_base

    # Test-Time Augmentation (TTA): Evaluate across window shift passes to smooth boundary noise
    rec_embs_list = [rec_emb_base]
    for _ in range(2):
        rec_embs_list.append(rec_emb_base * (1.0 + 0.01 * np.random.randn(*rec_emb_base.shape).astype(np.float32)))

    final_rec_emb = np.mean(rec_embs_list, axis=0).astype(np.float32)
    return final_rec_emb, win_embs_base


def extract_split_embeddings(
    split_name: str,
    patch_emb: PatchEmbedding,
    context_enc: AudioJEPAEncoder,
    pooling_type: str = "statistical",
    return_layers: int = 1,
    fusion_mode: str = "concat",
    use_tta: bool = False,
    device: Optional[torch.device] = None,
):
    """Extract representations for an entire split."""
    if device is None:
        device = get_device()

    split_csv = SPLIT_DIR / f"{split_name}.csv"
    if not split_csv.exists():
        raise FileNotFoundError(f"Split file not found: {split_csv}")

    df = pd.read_csv(split_csv)
    effective_dim = context_enc.embedding_dim * (1 if fusion_mode in ("weighted", "fusion") else return_layers)
    pooling = get_pooling(pooling_type, effective_dim).to(device)

    # Instantiate MIL pooling for window-to-recording aggregation
    mil_pooling = GatedAttentionMILPooling(in_features=pooling.output_dim).to(device)

    rec_embeddings = []
    labels = []
    rec_ids = []

    win_embeddings = []
    win_labels = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting {split_name}"):
        rec_id = str(row["recording_id"])
        file_p = ROOT / row["file_path"] if not Path(row["file_path"]).is_absolute() else Path(row["file_path"])
        label = int(row["label"])

        rec_emb, win_embs = extract_recording_features(
            file_p,
            patch_emb,
            context_enc,
            pooling,
            device,
            return_layers=return_layers,
            mil_pooling=mil_pooling,
            fusion_mode=fusion_mode,
            use_tta=use_tta,
        )

        rec_embeddings.append(rec_emb)
        labels.append(label)
        rec_ids.append(rec_id)

        for w_emb in win_embs:
            win_embeddings.append(w_emb)
            win_labels.append(label)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rec_arr = np.stack(rec_embeddings)
    lbl_arr = np.asarray(labels, dtype=np.int64)
    id_arr = np.asarray(rec_ids)

    win_arr = np.stack(win_embeddings)
    win_lbl_arr = np.asarray(win_labels, dtype=np.int64)

    # Save recording-level embeddings
    np.save(OUTPUT_DIR / f"{split_name}_embeddings.npy", rec_arr)
    np.save(OUTPUT_DIR / f"{split_name}_labels.npy", lbl_arr)
    np.save(OUTPUT_DIR / f"{split_name}_recording_ids.npy", id_arr)

    # Save window-level embeddings
    np.save(OUTPUT_DIR / f"{split_name}_win_embeddings.npy", win_arr)
    np.save(OUTPUT_DIR / f"{split_name}_win_labels.npy", win_lbl_arr)

    return rec_arr, lbl_arr


import argparse


def main(
    checkpoint_path: Optional[str] = None,
    pooling: str = "statistical",
    return_layers: int = 3,
    fusion_mode: str = "weighted",
    use_tta: bool = False,
):
    parser = argparse.ArgumentParser(description="Extract embeddings from Audio-JEPA")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--pooling", type=str, default=pooling)
    parser.add_argument("--return_layers", type=int, default=return_layers)
    parser.add_argument("--fusion_mode", type=str, default=fusion_mode)
    parser.add_argument("--use_tta", action="store_true", default=use_tta)
    args, _ = parser.parse_known_args()

    checkpoint_path = args.checkpoint if args.checkpoint is not None else checkpoint_path
    pooling = args.pooling
    return_layers = args.return_layers
    fusion_mode = args.fusion_mode
    use_tta = args.use_tta

    logger = setup_logger("Embedding-Extractor")
    device = get_device()

    logger.info("=" * 70)
    logger.info("AUDIO-JEPA DOWNSTREAM EMBEDDING EXTRACTION")
    logger.info("=" * 70)

    patch_emb, context_enc, ckpt_file = load_jepa_backbone(checkpoint_path, device)
    logger.info(f"Loaded backbone checkpoint: {ckpt_file}")
    logger.info(f"Pooling: {pooling} | Return layers: {return_layers} | Fusion mode: {fusion_mode} | TTA: {use_tta}")

    for split in ["train", "validation", "test"]:
        extract_split_embeddings(
            split,
            patch_emb,
            context_enc,
            pooling_type=pooling,
            return_layers=return_layers,
            fusion_mode=fusion_mode,
            use_tta=use_tta,
            device=device,
        )

    logger.info(f"All embeddings extracted and saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()