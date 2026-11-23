"""
Signal Normalization Utilities
==============================

Normalization methods for heart sound (PCG) recordings.
Includes Median Absolute Deviation (MAD) robust normalization.
"""

from __future__ import annotations

import numpy as np


def robust_normalize(signal_data: np.ndarray) -> np.ndarray:
    """
    Median Absolute Deviation (MAD) normalization.
    Resistant to amplitude click and spike artifacts in PCG recordings.
    """
    median = np.median(signal_data)
    mad = np.median(np.abs(signal_data - median))

    if mad < 1e-8:
        out = signal_data - median
    else:
        out = (signal_data - median) / (mad + 1e-8)

    return out.astype(np.float32)


def pcg_compression(signal_data: np.ndarray) -> np.ndarray:
    """
    Dynamic range compression for mobile phone / noisy recordings.
    """
    compressed = np.sign(signal_data) * np.log1p(5.0 * np.abs(signal_data))
    return compressed.astype(np.float32)