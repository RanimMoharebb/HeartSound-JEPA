"""
Heart Sound Signal Filtering
============================

Digital filters used in preprocessing heart sound (PCG) signals.
Implements Second-Order Sections (SOS) for numerical stability and speed.
"""

from __future__ import annotations

import numpy as np
import scipy.signal as signal

DEFAULT_LOWCUT = 25.0
DEFAULT_HIGHCUT = 400.0
DEFAULT_ORDER = 3


def get_bandpass_sos(
    sample_rate: int = 1000,
    lowcut: float = DEFAULT_LOWCUT,
    highcut: float = DEFAULT_HIGHCUT,
    order: int = DEFAULT_ORDER,
) -> np.ndarray:
    """
    Pre-compute Butterworth band-pass filter in Second-Order Sections (SOS).
    """
    nyquist = sample_rate * 0.5
    low = lowcut / nyquist
    high = min(highcut / nyquist, 0.999)
    return signal.butter(order, [low, high], btype="band", output="sos")


# Cached default SOS filter for 1000 Hz target SR
_DEFAULT_SOS_1000 = get_bandpass_sos(1000, DEFAULT_LOWCUT, DEFAULT_HIGHCUT, DEFAULT_ORDER)


def bandpass_filter(
    signal_data: np.ndarray,
    sample_rate: int = 1000,
    lowcut: float = DEFAULT_LOWCUT,
    highcut: float = DEFAULT_HIGHCUT,
    order: int = DEFAULT_ORDER,
) -> np.ndarray:
    """
    Apply Butterworth band-pass filtering using numerically stable SOS format.

    Parameters
    ----------
    signal_data : np.ndarray
        Input audio signal (1D array).
    sample_rate : int
        Sampling frequency in Hz.
    lowcut : float
        Lower cutoff frequency in Hz (default: 25 Hz).
    highcut : float
        Upper cutoff frequency in Hz (default: 400 Hz).
    order : int
        Filter order (default: 3).

    Returns
    -------
    np.ndarray
        Filtered signal (float32).
    """
    if (
        sample_rate == 1000
        and lowcut == DEFAULT_LOWCUT
        and highcut == DEFAULT_HIGHCUT
        and order == DEFAULT_ORDER
    ):
        sos = _DEFAULT_SOS_1000
    else:
        sos = get_bandpass_sos(sample_rate, lowcut, highcut, order)

    filtered = signal.sosfiltfilt(sos, signal_data)
    return filtered.astype(np.float32)


def soft_lowpass(
    signal_data: np.ndarray,
    sample_rate: int = 1000,
    cutoff: float = 450.0,
    order: int = 2,
) -> np.ndarray:
    """
    Gentle low-pass filter to suppress high-frequency noise.
    """
    nyquist = sample_rate * 0.5
    fc = min(cutoff / nyquist, 0.999)
    sos = signal.butter(order, fc, btype="low", output="sos")
    return signal.sosfiltfilt(sos, signal_data).astype(np.float32)


def adaptive_spectral_subtraction(
    signal_data: np.ndarray,
    frame_len: int = 128,
    hop_len: int = 64,
    noise_quantile: float = 0.15,
    over_subtraction: float = 1.2,
) -> np.ndarray:
    """
    Adaptive Spectral Subtraction to suppress non-cardiac friction noise.
    Estimates the stationary noise floor during quiescent cardiac intervals (lower quantile)
    and subtracts it from the short-time magnitude spectrum.
    """
    if len(signal_data) < frame_len:
        return signal_data.astype(np.float32)

    stft = signal.stft(signal_data, nperseg=frame_len, noverlap=frame_len - hop_len)[2]
    mag = np.abs(stft)
    phase = np.angle(stft)

    noise_floor = np.quantile(mag, q=noise_quantile, axis=1, keepdims=True)
    clean_mag = np.maximum(mag - over_subtraction * noise_floor, 0.05 * mag)

    clean_stft = clean_mag * np.exp(1j * phase)
    _, clean_signal = signal.istft(clean_stft, nperseg=frame_len, noverlap=frame_len - hop_len)

    if len(clean_signal) < len(signal_data):
        clean_signal = np.pad(clean_signal, (0, len(signal_data) - len(clean_signal)))
    else:
        clean_signal = clean_signal[: len(signal_data)]

    return clean_signal.astype(np.float32)