"""
Signal normalization utilities.
"""

from __future__ import annotations

import numpy as np


def robust_normalize(signal_data: np.ndarray) -> np.ndarray:
    """
    Median Absolute Deviation normalization.
    """

    median = np.median(signal_data)

    mad = np.median(np.abs(signal_data - median))

    if mad < 1e-8:
        return signal_data - median

    return (signal_data - median) / (mad + 1e-8)


def pcg_compression(signal_data: np.ndarray) -> np.ndarray:
    """
    Dynamic range compression.

    Mainly used for mobile-phone recordings.
    """

    return np.sign(signal_data) * np.log1p(5 * np.abs(signal_data))