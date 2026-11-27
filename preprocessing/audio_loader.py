"""
Audio Loading Utilities
=======================

Loads heart sound recordings (WAV/FLAC) with high performance and automatic resampling.
"""

from __future__ import annotations

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

from pathlib import Path
import librosa
import numpy as np
import soundfile as sf


def load_audio(
    file_path: str | Path,
    target_sr: int = 1000,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """
    Load audio and resample to target sampling rate.

    Parameters
    ----------
    file_path : str or Path
        Path to audio file.
    target_sr : int
        Target sample rate in Hz (default: 1000).
    mono : bool
        Whether to convert multi-channel audio to mono.

    Returns
    -------
    signal : np.ndarray (float32, 1D)
    sample_rate : int
    """
    path_str = str(file_path)

    try:
        # Fast C-native loading via soundfile
        signal_data, original_sr = sf.read(path_str, dtype="float32", always_2d=False)
        if mono and signal_data.ndim > 1:
            signal_data = np.mean(signal_data, axis=1 if signal_data.shape[1] < signal_data.shape[0] else 0)
    except Exception:
        # Fallback to librosa if soundfile encounters unsupported format
        signal_data, original_sr = librosa.load(path_str, sr=None, mono=mono)

    # Ensure 1D float32
    signal_data = np.squeeze(signal_data).astype(np.float32)

    # Resample if sample rates differ
    if original_sr != target_sr:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(original_sr, target_sr)
        up = target_sr // g
        down = original_sr // g
        signal_data = resample_poly(signal_data, up, down).astype(np.float32)

    return signal_data, target_sr