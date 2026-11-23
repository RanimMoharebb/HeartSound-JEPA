"""
Unit Tests for HeartSoundDataset.
"""

import unittest
from pathlib import Path
import torch

from datasets.heart_sound_dataset import HeartSoundDataset

ROOT = Path(__file__).resolve().parents[1]


class TestDataset(unittest.TestCase):

    def test_dataset_indexing_and_loading(self):
        sample_wav = ROOT / "data" / "raw" / "training-a" / "a0001.wav"
        if not sample_wav.exists():
            self.skipTest(f"Sample audio not found: {sample_wav}")

        ds = HeartSoundDataset([sample_wav], labels=[1], cache_preprocessed=True)
        self.assertGreater(len(ds), 0)

        item = ds[0]
        self.assertIsInstance(item, tuple)
        mel, label = item
        self.assertEqual(mel.shape[0], 1)
        self.assertEqual(mel.shape[1], 128)  # 128 mel bins
        self.assertEqual(label.item(), 1)
        self.assertTrue(torch.isfinite(mel).all())


if __name__ == "__main__":
    unittest.main()
