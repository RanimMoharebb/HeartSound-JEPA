"""
Heart Sound Dataset
===================

Each dataset item represents ONE fixed-length window from a heart sound recording.

Pipeline (strictly compatible with baseline standards):
1. Audio loading & resampling to 1000 Hz
2. Butterworth band-pass filter (25–400 Hz, order 3, SOS)
3. Robust MAD (Median Absolute Deviation) normalization
4. 5.0-second segmentation with 2.5-second hop (50% overlap)
5. Log Mel Spectrogram generation (128 mels, n_fft=1024, hop=64)

Output:
    Mel spectrogram tensor of shape (1, 128, 79) or (1, 128, 80)
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Any
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from preprocessing.audio_loader import load_audio
from preprocessing.filters import bandpass_filter
from preprocessing.normalization import robust_normalize
from preprocessing.spectrogram import MelSpectrogramGenerator
from utils.config import CONFIGS


class HeartSoundDataset(Dataset):
    """
    Heart sound dataset where each item represents one preprocessed window.

    Parameters
    ----------
    file_paths : Sequence[str | Path]
        List of audio file paths.
    labels : Sequence[int] | None
        Corresponding integer labels (0=Normal, 1=Abnormal) per recording.
    cache_preprocessed : bool
        If True, caches preprocessed 1D signals in memory to eliminate redundant
        I/O and filtering across multiple epochs and window accesses.
    """

    def __init__(
        self,
        file_paths: Sequence[str | Path],
        labels: Sequence[int] | None = None,
        cache_preprocessed: bool = True,
    ):
        self.file_paths = [Path(p) for p in file_paths]
        self.labels = labels
        self.cache_preprocessed = cache_preprocessed
        self._signal_cache: dict[str, np.ndarray] = {}

        if labels is not None and len(labels) != len(self.file_paths):
            raise ValueError("labels must have the same length as file_paths")

        # Map file_path to its recording label
        self.file_to_label = {}
        if labels is not None:
            for path, label in zip(self.file_paths, labels):
                self.file_to_label[str(path)] = int(label)

        # Preprocessing configuration
        preprocessing_cfg = CONFIGS["preprocessing"]
        self.sample_rate = preprocessing_cfg["sample_rate"]

        filter_cfg = preprocessing_cfg["filter"]
        self.lowcut = filter_cfg["lowcut"]
        self.highcut = filter_cfg["highcut"]
        self.filter_order = filter_cfg["order"]

        segmentation_cfg = preprocessing_cfg["segmentation"]
        self.window_seconds = segmentation_cfg["window_size_seconds"]
        self.hop_seconds = segmentation_cfg["hop_size_seconds"]

        self.window_samples = int(round(self.window_seconds * self.sample_rate))
        self.hop_samples = int(round(self.hop_seconds * self.sample_rate))

        self.mel_generator = MelSpectrogramGenerator()

        # Build index of (file_path, window_index)
        self.samples: list[tuple[Path, int]] = []
        self._build_index()

    def _build_index(self):
        """Build sample index from audio file duration without loading full waveforms."""
        for file_path in self.file_paths:
            try:
                info = sf.info(str(file_path))
                original_samples = info.frames
                original_sr = info.samplerate
            except Exception as exc:
                raise RuntimeError(f"Could not read audio metadata: {file_path}") from exc

            duration_seconds = original_samples / original_sr
            target_samples = int(round(duration_seconds * self.sample_rate))

            if target_samples < self.window_samples:
                num_windows = 0
            else:
                num_windows = ((target_samples - self.window_samples) // self.hop_samples) + 1

            for window_index in range(num_windows):
                self.samples.append((file_path, window_index))

    def __len__(self) -> int:
        return len(self.samples)

    def _preprocess_recording(self, file_path: Path) -> np.ndarray:
        key = str(file_path)
        if self.cache_preprocessed and key in self._signal_cache:
            return self._signal_cache[key]

        # 1. Load + resample to target sampling rate (1000 Hz)
        signal, sample_rate = load_audio(
            file_path=file_path,
            target_sr=self.sample_rate,
            mono=True,
        )

        # 2. Band-pass filter (25-400 Hz Butterworth SOS)
        signal = bandpass_filter(
            signal_data=signal,
            sample_rate=sample_rate,
            lowcut=self.lowcut,
            highcut=self.highcut,
            order=self.filter_order,
        )

        # 3. Robust MAD normalization
        signal = robust_normalize(signal)

        if self.cache_preprocessed:
            self._signal_cache[key] = signal

        return signal

    def _get_window(self, signal: np.ndarray, window_index: int) -> np.ndarray:
        start = window_index * self.hop_samples
        end = start + self.window_samples
        window = signal[start:end]

        if len(window) != self.window_samples:
            raise RuntimeError(
                f"Invalid window length: expected {self.window_samples}, got {len(window)}"
            )
        return window

    def __getitem__(self, index: int) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        file_path, window_index = self.samples[index]

        signal = self._preprocess_recording(file_path)
        window = self._get_window(signal, window_index)
        mel = self.mel_generator(window)

        mel_tensor = torch.from_numpy(mel).float().unsqueeze(0)  # (1, 128, T)

        if not torch.isfinite(mel_tensor).all():
            raise ValueError(f"Non-finite values in spectrogram: {file_path}, win {window_index}")

        if self.labels is None:
            return mel_tensor

        label = torch.tensor(self.file_to_label[str(file_path)], dtype=torch.long)
        return mel_tensor, label