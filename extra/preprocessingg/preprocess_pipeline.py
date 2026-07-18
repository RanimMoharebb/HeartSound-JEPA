import os
import glob
import numpy as np
import soundfile as sf

from .audio_preprocessing import *
from .segmentation import segment_signal
from .mfcc_build import extract_mfcc
WAV_OUT = "preprocessed_segments/wav"
MFCC_OUT = "preprocessed_segments/mfcc"

os.makedirs(WAV_OUT, exist_ok=True)
os.makedirs(MFCC_OUT, exist_ok=True)

def preprocess_file(path):
    signal, sr = load_raw_audio(path)
    if signal is None:
        return []

    signal = to_mono(signal)
    signal = remove_dc(signal)
    signal = resample(signal, sr, 1000)
    signal = normalize(signal)
    signal = bandpass_filter(signal)
    signal = median_denoise(signal)

    segments = segment_signal(signal)

    base = os.path.splitext(os.path.basename(path))[0]
    meta = []

    for i, seg in enumerate(segments):
        wav_path = os.path.join(WAV_OUT, f"{base}_seg{i}.wav")
        sf.write(wav_path, seg, 1000)

        mfcc = extract_mfcc(seg)
        mfcc_path = os.path.join(MFCC_OUT, f"{base}_seg{i}_mfcc.npy")
        np.save(mfcc_path, mfcc)

        meta.append({"audio_base": base, "seg_idx": i, "path": mfcc_path})

    return meta

def preprocess_folder(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.wav")))
    all_meta = []

    total = len(files)
    print(f"\nProcessing {total} audio files from {os.path.basename(folder)}...\n")

    for idx, f in enumerate(files, start=1):

        # every 50 files
        if idx % 50 == 0 or idx == 1:
            print(f"  → Processing file {idx}/{total}: {os.path.basename(f)}")

        all_meta.extend(preprocess_file(f))

    print(f"\n✓ Completed folder: {os.path.basename(folder)}\n")
    return all_meta
