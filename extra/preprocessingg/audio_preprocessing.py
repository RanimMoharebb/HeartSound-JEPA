import librosa
import numpy as np
from scipy.signal import butter, filtfilt, medfilt

SR = 1000
BANDPASS_LOW = 20
BANDPASS_HIGH = 480
BANDPASS_ORDER = 4

def load_raw_audio(path):
    try:
        signal, sr = librosa.load(path, sr=None, mono=False)
        return signal, sr
    except:
        return None, None

def to_mono(signal):
    if signal.ndim == 1:
        return signal
    return np.mean(signal, axis=0)

def remove_dc(signal):
    return signal - np.mean(signal)

def resample(signal, orig_sr, target_sr=SR):
    if orig_sr == target_sr:
        return signal
    return librosa.resample(signal, orig_sr=orig_sr, target_sr=target_sr)

def normalize(signal):
    m = np.max(np.abs(signal))
    return signal if m < 1e-8 else signal / m

def bandpass_filter(x, fs=SR):
    nyq = fs / 2
    low = BANDPASS_LOW / nyq
    high = min(BANDPASS_HIGH / nyq, 0.999)
    b, a = butter(BANDPASS_ORDER, [low, high], btype='band')
    return filtfilt(b, a, x)

def median_denoise(x, kernel_size=5):
    return medfilt(x, kernel_size=kernel_size)
