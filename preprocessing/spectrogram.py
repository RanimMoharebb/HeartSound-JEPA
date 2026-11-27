"""
Mel Spectrogram Generation

Converts a heart sound waveform into a log Mel spectrogram
that will be used as the input to Audio-JEPA.
"""

from __future__ import annotations

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import librosa
import numpy as np

from utils.config import CONFIGS


class MelSpectrogramGenerator:
    """
    Generate log Mel spectrograms from PCG signals.
    """

    def __init__(self):

        cfg = CONFIGS["preprocessing"]["mel_spectrogram"]

        self.sample_rate = CONFIGS["preprocessing"]["sample_rate"]

        self.n_fft = cfg["n_fft"]
        self.hop_length = cfg["hop_length"]
        self.n_mels = cfg["n_mels"]
        self.f_min = cfg["f_min"]
        self.f_max = cfg["f_max"]

    def __call__(self, signal: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        signal : np.ndarray
            1D normalized heart sound.

        Returns
        -------
        np.ndarray
            Log Mel spectrogram
            Shape = (n_mels, time_frames)
        """

        mel = librosa.feature.melspectrogram(
            y=signal,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            fmin=self.f_min,
            fmax=self.f_max,
            power=2.0,
        )

        mel_db = librosa.power_to_db(
            mel,
            ref=np.max,
        )

        return mel_db.astype(np.float32)