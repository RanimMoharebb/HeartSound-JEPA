"""
Heart Sound Signal Segmentation
================================

Splits preprocessed PCG recordings into fixed-length overlapping windows.
"""

from __future__ import annotations

import numpy as np


DEFAULT_WINDOW_SECONDS = 5.0
DEFAULT_HOP_SECONDS = 2.5
DEFAULT_SAMPLE_RATE = 1000


def segment_signal(
    signal_data: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    hop_seconds: float = DEFAULT_HOP_SECONDS,
) -> np.ndarray:
    """
    Split a 1D signal into fixed-length overlapping windows.

    Incomplete final windows are discarded.

    Parameters
    ----------
    signal_data : np.ndarray
        1D preprocessed audio signal.
    sample_rate : int
        Sampling rate in Hz.
    window_seconds : float
        Window duration in seconds.
    hop_seconds : float
        Distance between consecutive windows in seconds.

    Returns
    -------
    np.ndarray
        Array with shape:

            (num_windows, window_samples)

        For the default configuration:

            window_samples = 5000
    """

    if signal_data.ndim != 1:
        raise ValueError("signal_data must be a 1D array")

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")

    if hop_seconds <= 0:
        raise ValueError("hop_seconds must be positive")

    window_size = int(round(window_seconds * sample_rate))
    hop_size = int(round(hop_seconds * sample_rate))

    if hop_size > window_size:
        raise ValueError("hop_seconds cannot be greater than window_seconds")

    if len(signal_data) < window_size:
        return np.empty((0, window_size), dtype=np.float32)

    starts = range(
        0,
        len(signal_data) - window_size + 1,
        hop_size,
    )

    windows = [
        signal_data[start:start + window_size]
        for start in starts
    ]

    return np.asarray(windows, dtype=np.float32)