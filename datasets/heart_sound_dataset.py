"""
Heart Sound Dataset

This dataset loads raw heart sound recordings and applies
the preprocessing pipeline on-the-fly.

Pipeline:

Raw Audio
    ↓
Load
    ↓
Band-pass Filter
    ↓
Normalize
    ↓
Mel Spectrogram (later)
"""

# from pathlib import Path

import torch
from torch.utils.data import Dataset

from preprocessing.audio_loader import load_audio
from preprocessing.filters import bandpass_filter
from preprocessing.normalization import robust_normalize
from utils.config import CONFIGS

from preprocessing.spectrogram import MelSpectrogramGenerator

class HeartSoundDataset(Dataset):

    def __init__(
        self,
        file_paths,
        labels=None,
    ):

        self.file_paths = file_paths
        self.labels = labels

        self.sample_rate = CONFIGS["preprocessing"]["sample_rate"]

        filter_cfg = CONFIGS["preprocessing"]["filter"]

        self.lowcut = filter_cfg["lowcut"]
        self.highcut = filter_cfg["highcut"]
        self.filter_order = filter_cfg["order"]

        # Create one Mel Spectrogram generator
        self.mel_generator = MelSpectrogramGenerator()     

    def __len__(self):

        return len(self.file_paths)

    def preprocess(self, file_path):

        signal, sr = load_audio(
            file_path=file_path,
            target_sr=self.sample_rate,
        )

        signal = bandpass_filter(
            signal_data=signal,
            sample_rate=sr,
            lowcut=self.lowcut,
            highcut=self.highcut,
            order=self.filter_order,
        )

        signal = robust_normalize(signal)

        mel = self.mel_generator(signal)

        return mel

    def __getitem__(self, index):

        signal = self.preprocess(self.file_paths[index])

        signal = torch.tensor(signal, dtype=torch.float32)

        # Add channel dimension
        # (1, n_mels, time_frames)
        signal = signal.unsqueeze(0)

        if self.labels is None:
            return signal

        label = torch.tensor(self.labels[index], dtype=torch.long)

        return signal, label