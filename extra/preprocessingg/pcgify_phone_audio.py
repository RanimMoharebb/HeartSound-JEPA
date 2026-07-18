import librosa
import numpy as np
import scipy.signal as signal


TARGET_SR = 1000   # same as PCG
LOW = 25           # PCG-band
HIGH = 400


# ---------------------------------------------------------
# 1. Load + Convert to Mono + Resample to PCG rate
# ---------------------------------------------------------
def load_and_resample(path):
    x, sr = librosa.load(path, sr=None, mono=True)

    # resample phone audio (44k/48k) to 1000 Hz like PCG
    x = librosa.resample(x, orig_sr=sr, target_sr=TARGET_SR)
    return x, TARGET_SR


# ---------------------------------------------------------
# 2. Bandpass 25–400 Hz to mimic stethoscope bandwidth
# ---------------------------------------------------------
def pcg_bandpass(x, sr=TARGET_SR):
    low = LOW / (sr/2)
    high = HIGH / (sr/2)
    b, a = signal.butter(4, [low, high], btype='band')
    return signal.filtfilt(b, a, x)


# ---------------------------------------------------------
# 3. Suppress high frequency noise (gentle low-pass)
# ---------------------------------------------------------
def soft_lowpass(x, sr=TARGET_SR, cutoff=450):
    fc = cutoff / (sr/2)
    b, a = signal.butter(2, fc, btype='low')
    return signal.filtfilt(b, a, x)


# ---------------------------------------------------------
# 4. Dynamic Range Compression
#    (PCG signals have “tight” amplitude range)
# ---------------------------------------------------------
def pcg_compress(x):
    # logarithmic compression
    x = np.sign(x) * np.log(1 + 5 * np.abs(x))
    return x


# ---------------------------------------------------------
# 5. Normalize to PCG amplitude distribution
# ---------------------------------------------------------
def normalize(x):
    return (x - np.median(x)) / (np.percentile(x, 75) - np.percentile(x, 25) + 1e-8)


# ---------------------------------------------------------
# 6. Final preprocessing wrapper
# ---------------------------------------------------------
def preprocess_phone_recording_to_pcg(path):
    """
    Input  : raw phone audio .wav
    Output : PCG-like signal (1 kHz, band-limited, compressed, normalized)
    """
    x, sr = load_and_resample(path)

    x = pcg_bandpass(x, sr)     # core PCG bandwidth
    x = soft_lowpass(x, sr)     # reduce hiss
    x = pcg_compress(x)         # PCG-like amplitude profile
    x = normalize(x)            # z-score-ish PCG normalization

    return x   # ready to be windowed and fed to TS2Vec
