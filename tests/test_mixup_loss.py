import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import traintest
import traintest_kd
from utilities.losses import cross_entropy_with_targets


class MixupLossTests(unittest.TestCase):
    def test_mixup_matches_weighted_class_losses_and_gradients(self):
        logits = torch.tensor([[0.2, 1.1, -0.4]], requires_grad=True)
        targets = torch.tensor([[0.0, 0.3, 0.7]])
        actual = cross_entropy_with_targets(logits, targets)
        expected = (0.3 * F.cross_entropy(logits, torch.tensor([1]))
                    + 0.7 * F.cross_entropy(logits, torch.tensor([2])))
        torch.testing.assert_close(actual, expected)
        actual_grad, = torch.autograd.grad(actual, logits)
        expected_grad, = torch.autograd.grad(expected, logits)
        torch.testing.assert_close(actual_grad, expected_grad)

    def test_one_hot_and_class_indices_match_standard_ce(self):
        logits = torch.tensor([[0.2, 1.1, -0.4], [2.0, -0.3, 0.4]])
        indices = torch.tensor([1, 0])
        expected = F.cross_entropy(logits, indices)
        for targets in (indices, F.one_hot(indices, num_classes=3).float()):
            with self.subTest(shape=tuple(targets.shape)):
                torch.testing.assert_close(
                    cross_entropy_with_targets(logits, targets), expected)

    def test_half_precision_extreme_logits_have_finite_loss_and_gradient(self):
        logits = torch.tensor([[1000.0, -1000.0]],
                              dtype=torch.float16, requires_grad=True)
        loss = cross_entropy_with_targets(logits, torch.tensor([[0.3, 0.7]]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(torch.isfinite(logits.grad).all().item())

    def test_both_validation_paths_use_logits_for_ce(self):
        logits = torch.tensor([[2.0, -1.0], [-0.5, 1.5]])
        labels = torch.eye(2)
        loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
        expected = F.cross_entropy(logits, torch.tensor([0, 1])).item()
        for module in (traintest, traintest_kd):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory(
                    dir=Path(__file__).resolve().parent) as directory:
                args = SimpleNamespace(loss_fn=nn.CrossEntropyLoss(), exp_dir=directory)
                stats, loss = module.validate(nn.Identity(), loader, args, 'test')
                self.assertAlmostEqual(float(loss), expected, places=6)
                self.assertEqual(stats[0]['acc'], 1.0)

    def test_standard_validation_keeps_bce_on_logits(self):
        logits = torch.tensor([[2.0, -1.0], [-0.5, 1.5]])
        labels = torch.eye(2)
        loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            args = SimpleNamespace(loss_fn=nn.BCEWithLogitsLoss(), exp_dir=directory)
            _, loss = traintest.validate(nn.Identity(), loader, args, 'test')
        self.assertAlmostEqual(float(loss), F.binary_cross_entropy_with_logits(
            logits, labels).item(), places=6)


if __name__ == '__main__':
    unittest.main()
