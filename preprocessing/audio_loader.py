"""
Audio loading utilities.
"""

from __future__ import annotations

import librosa
import numpy as np


def load_audio(
    file_path: str,
    target_sr: int = 1000,
    mono: bool = True,
):
    """
    Load audio and resample.

    Returns
    -------
    signal : np.ndarray
    sample_rate : int
    """

    signal_data, original_sr = librosa.load(
        file_path,
        sr=None,
        mono=mono,
    )

    if original_sr != target_sr:
        signal_data = librosa.resample(
            signal_data,
            orig_sr=original_sr,
            target_sr=target_sr,
        )

    return signal_data.astype(np.float32), target_sr