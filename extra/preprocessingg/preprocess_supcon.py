import os
import numpy as np
import soundfile as sf
import resampy
import scipy.signal as signal
import pandas as pd
from tqdm import tqdm
from joblib import Parallel, delayed
import warnings

warnings.filterwarnings('ignore')

# Dataset Paths
RAW_DATA_1  = "E:/training"
RAW_DATA_2  = "E:/HeartWave_dataset_raw"
OUTPUT_DIR  = "./processed_supcon"
TARGET_SR   = 1000
LOWCUT      = 25
HIGHCUT     = 400

# Pre-compute SOS filter coefficients ONCE (not per file)
_SOS = signal.butter(3, [LOWCUT, HIGHCUT], btype='band', fs=TARGET_SR, output='sos')

def bandpass_filter_sos(x):
    """Uses pre-computed SOS — no recomputation per file."""
    return signal.sosfiltfilt(_SOS, x)

def normalize_robust(x):
    median = np.median(x)
    mad    = np.median(np.abs(x - median))
    if mad < 1e-8:
        return x - median
    return (x - median) / (mad + 1e-8)

def load_labels_dataset1(raw_data_dir):
    labels_dict = {}
    for root, _, files in os.walk(raw_data_dir):
        for file in files:
            if file.lower() != 'reference.csv':
                continue
            csv_path = os.path.join(root, file)
            try:
                df = pd.read_csv(csv_path, header=None, sep=',', dtype=str)
                for _, row in df.iterrows():
                    filename  = row[0].strip()
                    if not filename.endswith('.wav'):
                        filename += '.wav'
                    label_str = row[1].strip().lower()
                    label = 0 if label_str in ('normal', 'n', '-1') else \
                            1 if label_str in ('abnormal', 'a', '1') else -1
                    labels_dict[filename] = label
            except Exception as e:
                print(f"Error reading {csv_path}: {e}")
    return labels_dict

def load_labels_dataset2(raw_data_dir):
    labels_dict = {}
    for root, _, files in os.walk(raw_data_dir):
        folder_name = os.path.basename(root)
        label = 0 if folder_name == 'Normal' else 1 if folder_name == 'Abnormal' else None
        if label is None:
            continue
        for file in files:
            if file.lower().endswith('.wav'):
                labels_dict[file] = label
    return labels_dict

def process_single_file(filepath, label):
    """
    Key speedup: soundfile + resampy instead of librosa.load().
    soundfile reads WAV/FLAC natively in C — much faster than librosa's audioread.
    resampy is faster than librosa's resampler for simple ratio resampling.
    """
    try:
        # soundfile reads the native sample rate instantly
        x, sr = sf.read(filepath, dtype='float32', always_2d=False)

        # If stereo, mix down to mono
        if x.ndim > 1:
            x = x.mean(axis=1)

        # Resample only if needed
        if sr != TARGET_SR:
            x = resampy.resample(x, sr, TARGET_SR, filter='kaiser_fast')

        x = bandpass_filter_sos(x)
        x = normalize_robust(x)
        return x, label, os.path.basename(filepath)
    except Exception as e:
        print(f"Failed: {filepath} — {e}")
        return None

def preprocess():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Scanning {RAW_DATA_1} and {RAW_DATA_2}...")
    labels_1 = load_labels_dataset1(RAW_DATA_1)
    labels_2 = load_labels_dataset2(RAW_DATA_2)

    files_to_process = []
    for root, _, files in os.walk(RAW_DATA_1):
        for file in files:
            if file in labels_1 and labels_1[file] != -1:
                files_to_process.append((os.path.join(root, file), labels_1[file]))

    for root, _, files in os.walk(RAW_DATA_2):
        for file in files:
            if file in labels_2:
                files_to_process.append((os.path.join(root, file), labels_2[file]))

    num_files = len(files_to_process)
    if num_files == 0:
        print("No recordings found. Check your E: drive paths.")
        return

    print(f"Found {num_files} recordings. Processing in parallel...")

    # Use loky backend (default) with real processes for CPU-bound work.
    # batch_size='auto' reduces IPC overhead on large datasets.
    results = Parallel(n_jobs=-1, backend='loky', batch_size='auto', verbose=0)(
        delayed(process_single_file)(f, l)
        for f, l in tqdm(files_to_process, unit='file')
    )

    # Filter and unzip results
    results = [r for r in results if r is not None]
    if not results:
        print("No valid recordings processed.")
        return

    all_signals, all_labels, all_filenames = zip(*results)

    # Save signals as object array (variable-length)
    signals_arr = np.empty(len(all_signals), dtype=object)
    for i, s in enumerate(all_signals):
        signals_arr[i] = s

    np.save(os.path.join(OUTPUT_DIR, "all_signals.npy"),   signals_arr,                          allow_pickle=True)
    np.save(os.path.join(OUTPUT_DIR, "all_labels.npy"),    np.array(all_labels,    dtype=np.int64))
    np.save(os.path.join(OUTPUT_DIR, "all_filenames.npy"), np.array(all_filenames, dtype=str))

    counts = np.bincount(np.array(all_labels, dtype=np.int64))
    print(f"\n--- SUCCESS ---")
    print(f"Total processed : {len(all_signals)}")
    print(f"  Normal        : {counts[0]}")
    print(f"  Abnormal      : {counts[1]}")
    print(f"Saved to        : {OUTPUT_DIR}")

if __name__ == '__main__':
    preprocess()