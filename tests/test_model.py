"""
Unit Tests for HeartSound-JEPA Model Components.
"""

import unittest
import torch

from models.patch_embedding import PatchEmbedding
from models.masking import RandomPatchMasking, BlockMasking, create_masking
from models.encoder import AudioJEPAEncoder
from models.target_encoder import AudioJEPATargetEncoder
from models.predictor import AudioJEPAPredictor
from models.pooling import MeanPooling, StatisticalPooling, AttentionPooling, GatedAttentionMILPooling
from models.classifier import HeartSoundClassifier
from training.ema import copy_encoder_to_target, update_ema


class TestModelComponents(unittest.TestCase):

    def setUp(self):
        self.B = 4
        self.H = 128
        self.W = 79
        self.dim = 128
        self.spec = torch.randn(self.B, 1, self.H, self.W)

    def test_patch_embedding(self):
        patch_emb = PatchEmbedding(patch_size=(16, 8), embedding_dim=self.dim, max_patches=256)
        patches = patch_emb(self.spec)
        self.assertEqual(patches.ndim, 3)
        self.assertEqual(patches.shape[0], self.B)
        self.assertEqual(patches.shape[2], self.dim)
        self.assertTrue(torch.isfinite(patches).all())

    def test_random_and_block_masking(self):
        patch_emb = PatchEmbedding(patch_size=(16, 8), embedding_dim=self.dim, max_patches=256)
        patches = patch_emb(self.spec)
        N = patches.shape[1]

        # Random Masking
        rand_mask = RandomPatchMasking(mask_ratio=0.5)
        vis, vis_idx, msk_idx = rand_mask(patches)
        self.assertEqual(vis.shape[0], self.B)
        self.assertEqual(len(vis_idx), self.B)
        self.assertEqual(len(msk_idx), self.B)
        self.assertEqual(len(vis_idx[0]) + len(msk_idx[0]), N)

        # Block Masking
        block_mask = BlockMasking(grid_size=(8, 10), mask_ratio=0.5)
        b_vis, b_vis_idx, b_msk_idx = block_mask(patches)
        self.assertEqual(b_vis.shape[0], self.B)
        self.assertEqual(len(b_vis_idx[0]) + len(b_msk_idx[0]), N)

    def test_encoder_and_target_encoder(self):
        enc = AudioJEPAEncoder(embedding_dim=self.dim, num_layers=2, num_heads=4)
        target_enc = AudioJEPATargetEncoder(embedding_dim=self.dim, num_layers=2, num_heads=4)

        x = torch.randn(self.B, 40, self.dim)
        out_enc = enc(x)
        out_target = target_enc(x)

        self.assertEqual(out_enc.shape, x.shape)
        self.assertEqual(out_target.shape, x.shape)

        # Multi-layer representation
        out_multi = enc(x, return_layers=2)
        self.assertEqual(out_multi.shape, (self.B, 40, self.dim * 2))

        # Weighted multi-layer fusion
        out_weighted = enc(x, return_layers=2, fusion_mode="weighted")
        self.assertEqual(out_weighted.shape, (self.B, 40, self.dim))

        # EMA update check
        copy_encoder_to_target(target_enc, enc)
        update_ema(target_enc, enc, decay=0.99)

    def test_predictor(self):
        pred = AudioJEPAPredictor(embedding_dim=self.dim, hidden_dim=64, num_layers=2, num_heads=4, max_patches=256)
        x_vis = torch.randn(self.B, 40, self.dim)
        vis_idx = [torch.arange(0, 40) for _ in range(self.B)]
        msk_idx = [torch.arange(40, 80) for _ in range(self.B)]

        pred_out = pred(x_vis, vis_idx, msk_idx, num_patches=80)
        self.assertEqual(pred_out.shape, (self.B, 40, self.dim))
        self.assertTrue(torch.isfinite(pred_out).all())

    def test_pooling_and_classifier(self):
        patch_emb = PatchEmbedding(patch_size=(16, 8), embedding_dim=self.dim, max_patches=256)
        enc = AudioJEPAEncoder(embedding_dim=self.dim, num_layers=2, num_heads=4)

        for pool_type in ["mean", "statistical", "attention"]:
            clf = HeartSoundClassifier(
                patch_embedding=patch_emb,
                context_encoder=enc,
                num_classes=2,
                pooling=pool_type,
                freeze_backbone=True,
            )
            logits = clf(self.spec)
            self.assertEqual(logits.shape, (self.B, 2))
            self.assertTrue(torch.isfinite(logits).all())

    def test_mil_pooling(self):
        mil = GatedAttentionMILPooling(in_features=128, hidden_dim=64)
        windows = torch.randn(13, 128)
        pooled, weights = mil(windows)
        self.assertEqual(pooled.shape, (128,))
        self.assertEqual(weights.shape, (13, 1))
        self.assertAlmostEqual(weights.sum().item(), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
