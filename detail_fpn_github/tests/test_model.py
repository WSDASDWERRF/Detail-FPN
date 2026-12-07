import unittest

import torch

from detailseg.data import fixed_splits, tile_starts
from detailseg.losses import bce_dice_loss
from detailseg.model import DetailFPNHead, SemanticFPNHead, build_model


def parameters(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


class ModelTests(unittest.TestCase):
    def test_detail_head_adds_21608_parameters(self) -> None:
        self.assertEqual(parameters(DetailFPNHead()) - parameters(SemanticFPNHead()), 21608)

    def test_forward_shape_and_finite_values(self) -> None:
        model = build_model(pretrained=False).eval()
        with torch.no_grad():
            output = model(torch.randn(1, 1, 256, 256))
        self.assertEqual(tuple(output.shape), (1, 1, 256, 256))
        self.assertTrue(torch.isfinite(output).all())

    def test_loss_is_finite(self) -> None:
        logits = torch.randn(2, 1, 32, 32, requires_grad=True)
        target = (torch.rand(2, 1, 32, 32) > 0.5).float()
        loss = bce_dice_loss(logits, target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logits.grad)


class DataTests(unittest.TestCase):
    def test_fixed_split_matches_cs1(self) -> None:
        splits = fixed_splits(724, 40, 144)
        self.assertEqual((splits["train"].start, splits["train"].stop), (0, 540))
        self.assertEqual((splits["val"].start, splits["val"].stop), (540, 580))
        self.assertEqual((splits["test"].start, splits["test"].stop), (580, 724))

    def test_cs1_tile_starts(self) -> None:
        self.assertEqual(tile_starts(889), [0, 256, 512, 633])
        self.assertEqual(tile_starts(952), [0, 256, 512, 696])


if __name__ == "__main__":
    unittest.main()
