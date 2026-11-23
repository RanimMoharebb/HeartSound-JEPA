"""
Single Audio Recording Inference.

Loads an arbitrary WAV/FLAC recording, applies the standardized preprocessing pipeline,
passes it through the Audio-JEPA encoder + classifier, and outputs:
- Class prediction (Normal / Abnormal)
- Abnormal probability score
- Confidence
- Window-by-window breakdown
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import torch

from preprocessing.audio_loader import load_audio
from preprocessing.filters import bandpass_filter
from preprocessing.normalization import robust_normalize
from preprocessing.segmentation import segment_signal
from preprocessing.spectrogram import MelSpectrogramGenerator
from models.patch_embedding import PatchEmbedding
from models.encoder import AudioJEPAEncoder
from models.classifier import HeartSoundClassifier
from utils.config import CONFIGS
from utils.device import get_device

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = ROOT / "checkpoints"


class HeartSoundPredictor:
    """
    Inference engine for heart sound recordings.
    """

    def __init__(
        self,
        classifier_weights: Optional[Path | str] = None,
        jepa_checkpoint: Optional[Path | str] = None,
        device: Optional[torch.device] = None,
    ):
        self.device = device or get_device()
        self.mel_gen = MelSpectrogramGenerator()

        # Load backbone
        if jepa_checkpoint is None:
            best_jepa = CHECKPOINT_DIR / "jepa_best.pt"
            if best_jepa.exists():
                jepa_p = best_jepa
            else:
                ckpts = sorted(CHECKPOINT_DIR.glob("jepa_epoch_*.pt"))
                jepa_p = ckpts[-1] if ckpts else None
        else:
            jepa_p = Path(jepa_checkpoint)

        if jepa_p is None or not jepa_p.exists():
            raise FileNotFoundError(f"JEPA checkpoint not found: {jepa_p}")

        ckpt = torch.load(str(jepa_p), map_location=self.device)
        cfg = ckpt.get("config", {})
        pf, pt = cfg.get("patch_size", (16, 8))
        emb_dim = int(cfg.get("embedding_dim", 768))
        enc_layers = int(cfg.get("encoder_layers", 12))

        patch_emb = PatchEmbedding(patch_size=(pf, pt), embedding_dim=emb_dim).to(self.device)
        patch_emb.load_state_dict(ckpt["patch_embedding"])

        context_enc = AudioJEPAEncoder(embedding_dim=emb_dim, num_layers=enc_layers).to(self.device)
        context_enc.load_state_dict(ckpt["context_encoder"])

        self.model = HeartSoundClassifier(
            patch_embedding=patch_emb,
            context_encoder=context_enc,
            num_classes=2,
            pooling="statistical",
            freeze_backbone=True,
        ).to(self.device)

        if classifier_weights and Path(classifier_weights).exists():
            self.model.load_state_dict(torch.load(str(classifier_weights), map_location=self.device))

        self.model.eval()

    def preprocess_signal(self, audio_path: str | Path) -> np.ndarray:
        """Standard preprocessing."""
        sig, sr = load_audio(audio_path, target_sr=1000, mono=True)
        filtered = bandpass_filter(sig, sample_rate=1000, lowcut=25, highcut=400, order=3)
        normalized = robust_normalize(filtered)
        return normalized

    @torch.no_grad()
    def predict(self, audio_path: str | Path) -> Dict[str, Any]:
        """
        Predict condition for a single audio file.
        """
        p = Path(audio_path)
        if not p.exists():
            raise FileNotFoundError(f"Audio file not found: {p}")

        norm_signal = self.preprocess_signal(p)
        windows = segment_signal(norm_signal, sample_rate=1000, window_seconds=5.0, hop_seconds=2.5)

        if len(windows) == 0:
            # For short recordings < 5s, pad to 5000 samples
            pad_len = 5000 - len(norm_signal)
            padded = np.pad(norm_signal, (0, max(0, pad_len)), mode="constant")
            windows = np.expand_dims(padded[:5000], axis=0)

        window_probs = []
        for w in windows:
            mel = self.mel_gen(w)
            mel_t = torch.from_numpy(mel).float().unsqueeze(0).unsqueeze(0).to(self.device)
            logits = self.model(mel_t)
            prob_abnormal = torch.softmax(logits, dim=-1)[0, 1].item()
            window_probs.append(prob_abnormal)

        avg_prob = float(np.mean(window_probs))
        pred_label = 1 if avg_prob >= 0.5 else 0
        pred_name = "Abnormal" if pred_label == 1 else "Normal"
        confidence = avg_prob if pred_label == 1 else (1.0 - avg_prob)

        return {
            "file_path": str(p),
            "prediction": pred_name,
            "label": pred_label,
            "probability_abnormal": avg_prob,
            "confidence": float(confidence),
            "num_windows": len(windows),
            "window_probabilities": window_probs,
        }


def predict_file(audio_path: str | Path) -> Dict[str, Any]:
    predictor = HeartSoundPredictor()
    return predictor.predict(audio_path)
