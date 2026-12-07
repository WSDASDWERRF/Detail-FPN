"""Losses and pixel-level metrics."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    dims = tuple(range(1, logits.ndim))
    intersection = (probability * target).sum(dim=dims)
    denominator = probability.sum(dim=dims) + target.sum(dim=dims)
    dice = (2.0 * intersection + smooth) / (denominator + smooth)
    return 1.0 - dice.mean()


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BCEWithLogits + soft Dice, the objective used for the detail model."""

    return F.binary_cross_entropy_with_logits(logits, target) + soft_dice_loss(logits, target)


def confusion(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> tuple[int, int, int, int]:
    pred = (torch.sigmoid(logits) >= threshold).bool()
    truth = target >= 0.5
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    tn = int((~pred & ~truth).sum())
    return tp, fp, fn, tn


def dice_from_counts(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom else 1.0


def iou_from_counts(tp: int, fp: int, fn: int) -> float:
    denom = tp + fp + fn
    return float(tp / denom) if denom else 1.0


def precision_from_counts(tp: int, fp: int) -> float | None:
    denom = tp + fp
    return float(tp / denom) if denom else None
