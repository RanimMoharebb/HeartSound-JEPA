"""
Single-recording preprocessing test.

This script verifies the complete preprocessing pipeline on one
PhysioNet/CinC 2016 heart sound recording before processing the
full dataset.
"""

from pathlib import Path

import numpy as np
import soundfile as sf

from preprocessing.audio_loader import load_audio
from preprocessing.filters import bandpass_filter
from preprocessing.normalization import robust_normalize
from preprocessing.segmentation import segment_signal
from preprocessing.spectrogram import MelSpectrogramGenerator


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

AUDIO_PATH = Path("data/raw/training-a/a0001.wav")

TARGET_SAMPLE_RATE = 1000
WINDOW_SECONDS = 5.0
HOP_SECONDS = 2.5


# ---------------------------------------------------------
# 1. Inspect original file
# ---------------------------------------------------------

original_info = sf.info(str(AUDIO_PATH))

print("=" * 70)
print("SINGLE RECORDING PREPROCESSING TEST")
print("=" * 70)

print(f"\nFile:")
print(f"  {AUDIO_PATH}")

print("\nOriginal audio:")
print(f"  Sample rate : {original_info.samplerate} Hz")
print(f"  Channels    : {original_info.channels}")
print(f"  Frames      : {original_info.frames}")
print(f"  Duration    : {original_info.duration:.2f} s")


# ---------------------------------------------------------
# 2. Load + resample
# ---------------------------------------------------------

signal, sample_rate = load_audio(
    AUDIO_PATH,
    target_sr=TARGET_SAMPLE_RATE,
    mono=True,
)

print("\nAfter loading/resampling:")
print(f"  Sample rate : {sample_rate} Hz")
print(f"  Samples     : {len(signal)}")
print(f"  Duration    : {len(signal) / sample_rate:.2f} s")
print(f"  Shape       : {signal.shape}")
print(f"  Dtype       : {signal.dtype}")


# ---------------------------------------------------------
# 3. Bandpass filter
# ---------------------------------------------------------

filtered = bandpass_filter(
    signal,
    sample_rate=sample_rate,
    lowcut=25,
    highcut=400,
    order=3,
)

print("\nAfter bandpass filtering:")
print(f"  Shape       : {filtered.shape}")
print(f"  Min         : {filtered.min():.6f}")
print(f"  Max         : {filtered.max():.6f}")
print(f"  Mean        : {filtered.mean():.6f}")
print(f"  Std         : {filtered.std():.6f}")


# ---------------------------------------------------------
# 4. MAD normalization
# ---------------------------------------------------------

normalized = robust_normalize(filtered)

print("\nAfter MAD normalization:")
print(f"  Shape       : {normalized.shape}")
print(f"  Min         : {normalized.min():.6f}")
print(f"  Max         : {normalized.max():.6f}")
print(f"  Mean        : {normalized.mean():.6f}")
print(f"  Std         : {normalized.std():.6f}")
print(f"  NaN count   : {np.isnan(normalized).sum()}")
print(f"  Inf count   : {np.isinf(normalized).sum()}")


# ---------------------------------------------------------
# 5. Segment into 5-second windows
# ---------------------------------------------------------

windows = segment_signal(
    normalized,
    sample_rate=sample_rate,
    window_seconds=WINDOW_SECONDS,
    hop_seconds=HOP_SECONDS,
)

print("\nAfter segmentation:")
print(f"  Number of windows : {len(windows)}")
print(f"  Window shape      : {windows.shape}")

if len(windows) > 0:
    print(f"  Expected samples  : {int(WINDOW_SECONDS * sample_rate)}")
    print(f"  First window min  : {windows[0].min():.6f}")
    print(f"  First window max  : {windows[0].max():.6f}")
    print(f"  First window mean : {windows[0].mean():.6f}")


# ---------------------------------------------------------
# 6. Mel spectrogram
# ---------------------------------------------------------

mel_generator = MelSpectrogramGenerator()

if len(windows) > 0:

    spectrograms = []

    for window in windows:
        mel = mel_generator(window)
        spectrograms.append(mel)

    spectrograms = np.stack(spectrograms)

    print("\nMel spectrogram:")
    print(f"  Shape             : {spectrograms.shape}")
    print(f"  Single window     : {spectrograms[0].shape}")
    print(f"  Min               : {spectrograms.min():.6f}")
    print(f"  Max               : {spectrograms.max():.6f}")
    print(f"  Mean              : {spectrograms.mean():.6f}")
    print(f"  Std               : {spectrograms.std():.6f}")
    print(f"  NaN count         : {np.isnan(spectrograms).sum()}")
    print(f"  Inf count         : {np.isinf(spectrograms).sum()}")

else:
    print("\nWARNING: No complete 5-second windows were produced.")


# ---------------------------------------------------------
# Final validation
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("VALIDATION")
print("=" * 70)

checks = {
    "Sample rate is 1000 Hz": sample_rate == 1000,
    "Signal is 1D": signal.ndim == 1,
    "Signal is finite": np.isfinite(signal).all(),
    "Filtered signal is finite": np.isfinite(filtered).all(),
    "Normalized signal is finite": np.isfinite(normalized).all(),
    "At least one window exists": len(windows) > 0,
}

if len(windows) > 0:
    checks["Windows have 5000 samples"] = windows.shape[1] == 5000
    checks["Spectrograms are finite"] = np.isfinite(spectrograms).all()
    checks["Spectrogram has 128 Mel bins"] = spectrograms.shape[1] == 128

for name, passed in checks.items():
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}")

print("\n" + "=" * 70)

if all(checks.values()):
    print("PREPROCESSING TEST PASSED")
else:
    print("PREPROCESSING TEST FAILED")

print("=" * 70)