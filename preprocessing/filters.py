"""
Heart Sound Signal Filtering

Contains all digital filters used in preprocessing.
"""

from __future__ import annotations

import numpy as np
import scipy.signal as signal


DEFAULT_LOWCUT = 25
DEFAULT_HIGHCUT = 400


def bandpass_filter(
    signal_data: np.ndarray,
    sample_rate: int,
    lowcut: float = DEFAULT_LOWCUT,
    highcut: float = DEFAULT_HIGHCUT,
    order: int = 3,
) -> np.ndarray:
    """
    Apply Butterworth band-pass filtering.

    Parameters
    ----------
    signal_data : np.ndarray
        Input audio signal.

    sample_rate : int
        Sampling frequency.

    lowcut : float
        Lower cutoff frequency.

    highcut : float
        Upper cutoff frequency.

    order : int
        Butterworth order.

    Returns
    -------
    np.ndarray
        Filtered signal.
    """

    nyquist = sample_rate * 0.5

    low = lowcut / nyquist
    high = highcut / nyquist

    b, a = signal.butter(order, [low, high], btype="band")

    return signal.filtfilt(b, a, signal_data)


def soft_lowpass(
    signal_data: np.ndarray,
    sample_rate: int,
    cutoff: float = 450,
    order: int = 2,
) -> np.ndarray:
    """
    Gentle low-pass filter to suppress high-frequency noise.
    """

    nyquist = sample_rate * 0.5
    fc = cutoff / nyquist

    b, a = signal.butter(order, fc, btype="low")

    return signal.filtfilt(b, a, signal_data)