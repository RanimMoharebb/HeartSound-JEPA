"""
Unit Tests for Training Losses and Step Consistency.
"""

import unittest
import torch

from training.losses import jepa_loss, FocalLoss


class TestTrainingModules(unittest.TestCase):

    def test_jepa_loss_types(self):
        preds = torch.randn(4, 20, 128, requires_grad=True)
        targets = torch.randn(4, 20, 128)

        for l_type in ["smooth_l1", "mse", "l1", "cosine"]:
            loss = jepa_loss(preds, targets, loss_type=l_type)
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(loss.item(), 0.0)

            # Test backward
            loss.backward(retain_graph=True)
            self.assertIsNotNone(preds.grad)
            preds.grad.zero_()

    def test_focal_loss(self):
        focal = FocalLoss(gamma=2.0)
        logits = torch.randn(8, 2, requires_grad=True)
        targets = torch.tensor([0, 1, 0, 1, 1, 0, 0, 1])

        loss = focal(logits, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logits.grad)


if __name__ == "__main__":
    unittest.main()
