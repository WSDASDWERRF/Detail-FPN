"""Sliding-window inference and boundary metrics."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .data import normalize_plane


def _starts(size: int, patch: int, stride: int) -> list[int]:
    if size < patch:
        raise ValueError(f"size {size} < patch {patch}")
    out = list(range(0, size - patch + 1, stride))
    if out[-1] != size - patch:
        out.append(size - patch)
    return out


@torch.no_grad()
def predict_slice(
    model: torch.nn.Module,
    plane: np.ndarray,
    lo: float,
    hi: float,
    *,
    patch_size: int = 256,
    stride: int = 192,
    device: torch.device | str = "cpu",
    amp: bool = True,
) -> np.ndarray:
    """Return a float32 probability map for one 2-D CT slice."""

    image = normalize_plane(plane, lo, hi)
    h, w = image.shape
    # Pad to the patch size so every window is valid.
    pad_h = max(0, patch_size - h)
    pad_w = max(0, patch_size - w)
    if pad_h or pad_w:
        image = np.pad(image, ((0, pad_h), (0, pad_w)), mode="reflect")
    padded_h, padded_w = image.shape
    accum = np.zeros((padded_h, padded_w), dtype=np.float32)
    weight = np.zeros((padded_h, padded_w), dtype=np.float32)
    ys = _starts(padded_h, patch_size, stride)
    xs = _starts(padded_w, patch_size, stride)
    device = torch.device(device)
    model.eval()
    for y in ys:
        for x in xs:
            tile = torch.from_numpy(image[y : y + patch_size, x : x + patch_size][None, None]).to(device)
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                logits = model(tile)
            prob = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
            accum[y : y + patch_size, x : x + patch_size] += prob
            weight[y : y + patch_size, x : x + patch_size] += 1.0
    prob = accum / np.maximum(weight, 1.0)
    return prob[:h, :w]


def _boundary(mask: np.ndarray) -> np.ndarray:
    """4-neighbour foreground boundary, with outside treated as background."""

    m = mask.astype(bool)
    padded = np.pad(m, 1, mode="constant", constant_values=False)
    eroded = (
        padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return m & ~eroded


def boundary_recall(probability: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> float:
    """Fraction of target-boundary pixels covered by the thresholded prediction."""

    pred = probability >= threshold
    edge = _boundary(target >= 0.5)
    total = int(edge.sum())
    if total == 0:
        return 1.0
    return float((pred & edge).sum() / total)
