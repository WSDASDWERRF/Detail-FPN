"""Detail-FPN: ConvNeXt-Tiny + full-resolution detail branch.

This is a clean, standalone implementation of the segmentation model used in
the CS1 volcanic-rock micro-CT experiments.  The semantic FPN path is kept
identical to the baseline; the only architectural change is a parallel
full-resolution branch fused before the 1x1 classifier.

Input:  [B, 1, H, W] normalized grayscale CT, H and W divisible by 4.
Output: [B, 1, H, W] logits.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticFPNHead(nn.Module):
    """Baseline semantic-only FPN head (parameter-count reference).

    Lateral 1x1 projections produce 64 channels at strides 4/8/16/32,
    top-down bilinear addition produces a stride-4 map, and a small 3x3
    refine block reduces it to 32 channels.  The final 4x upsample restores
    the input resolution before the 1x1 classifier.
    """

    def __init__(self) -> None:
        super().__init__()
        self.lateral = nn.ModuleList(
            [nn.Conv2d(channels, 64, 1) for channels in (96, 192, 384, 768)]
        )
        self.refine = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.GELU(),
        )
        self.out = nn.Conv2d(32, 1, 1)

    def semantic_features(self, feats: list[torch.Tensor]) -> torch.Tensor:
        pyramid = [lateral(feature) for lateral, feature in zip(self.lateral, feats)]
        x = pyramid[-1]
        for i in (2, 1, 0):
            x = F.interpolate(
                x, size=pyramid[i].shape[-2:], mode="bilinear", align_corners=False
            ) + pyramid[i]
        return self.refine(x)

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        x = F.interpolate(
            self.semantic_features(feats),
            scale_factor=4,
            mode="bilinear",
            align_corners=False,
        )
        return self.out(x)


class _SemanticPath(nn.Module):
    """Shared stride-4 semantic path (laterals + top-down refine)."""

    def __init__(self) -> None:
        super().__init__()
        self.lateral = nn.ModuleList(
            [nn.Conv2d(channels, 64, 1) for channels in (96, 192, 384, 768)]
        )
        self.refine = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.GELU(),
        )

    def semantic_features(self, feats: list[torch.Tensor]) -> torch.Tensor:
        pyramid = [lateral(feature) for lateral, feature in zip(self.lateral, feats)]
        x = pyramid[-1]
        for i in (2, 1, 0):
            x = F.interpolate(
                x, size=pyramid[i].shape[-2:], mode="bilinear", align_corners=False
            ) + pyramid[i]
        return self.refine(x)


class DetailFPNHead(_SemanticPath):
    """Semantic FPN path plus a full-resolution detail branch.

    Forward::

        semantic32 @ stride 4 --(4x bilinear)--> 32 @ full
        normalized input      --(detail branch)--> 24 @ full
        concat(32 + 24 = 56)  --(3x3, GELU)--> 32 @ full --(1x1)--> 1 @ full

    The detail branch adds 5,448 parameters; the fusion block adds 16,160.
    """

    def __init__(self) -> None:
        super().__init__()
        self.detail = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(56, 32, 3, padding=1),
            nn.GELU(),
        )
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, feats: list[torch.Tensor], detail_input: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(
            self.semantic_features(feats),
            scale_factor=4,
            mode="bilinear",
            align_corners=False,
        )
        if detail_input.shape[-2:] != x.shape[-2:]:
            raise ValueError(
                "Detail input and upsampled semantic map must share full resolution: "
                f"{tuple(detail_input.shape[-2:])} vs {tuple(x.shape[-2:])}"
            )
        d = self.detail(detail_input)
        return self.out(self.fuse(torch.cat([x, d], dim=1)))


class DetailConvNeXt(nn.Module):
    """ConvNeXt-Tiny encoder with the detail-augmented FPN head."""

    def __init__(self, weights: bool = True) -> None:
        super().__init__()
        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

        base = convnext_tiny(
            weights=ConvNeXt_Tiny_Weights.DEFAULT if weights else None
        )
        self.features = base.features
        self.head = DetailFPNHead()

    def extract_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        rgb = x.repeat(1, 3, 1, 1)
        feats: list[torch.Tensor] = []
        for index, layer in enumerate(self.features):
            rgb = layer(rgb)
            if index in (1, 3, 5, 7):
                feats.append(rgb)
        return feats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"Expected [B,1,H,W] input, got {tuple(x.shape)}")
        if x.shape[-2] % 4 or x.shape[-1] % 4:
            raise ValueError(
                "H and W must be divisible by 4 for the stride-4 FPN path: "
                f"{tuple(x.shape[-2:])}"
            )
        return self.head(self.extract_features(x), x)


def build_model(pretrained: bool = True) -> DetailConvNeXt:
    """Construct the model.

    ``pretrained=True`` downloads torchvision's ImageNet ConvNeXt-Tiny
    weights.  Set ``False`` for offline use or before loading a local
    checkpoint.
    """

    return DetailConvNeXt(weights=pretrained)
