"""Data loading, fixed splits, normalization and 256x256 tiling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

PATCH_SIZE = 256
TILES_PER_SLICE = 16


def load_volume(path: str | Path, mmap: bool = True) -> np.ndarray:
    """Load a 3-D array in ZYX order from ``.npy``."""

    array = np.load(Path(path), mmap_mode="r" if mmap else None)
    if array.ndim != 3:
        raise ValueError(f"Expected a 3-D ZYX array, got shape {array.shape}")
    return array


def fixed_splits(n_slices: int, val_slices: int = 40, test_slices: int = 144) -> dict[str, range]:
    """Full-slice split used in the CS1 study: train, then validation, then test."""

    if val_slices < 1 or test_slices < 1 or val_slices + test_slices >= n_slices:
        raise ValueError("val_slices and test_slices must leave at least one training slice")
    n_train = n_slices - val_slices - test_slices
    return {
        "train": range(0, n_train),
        "val": range(n_train, n_train + val_slices),
        "test": range(n_train + val_slices, n_slices),
    }


def train_percentiles(
    ct: np.ndarray,
    slices: range,
    *,
    lower: float = 1.0,
    upper: float = 99.0,
    max_samples: int = 20_000_000,
    seed: int = 0,
) -> tuple[float, float]:
    """1st/99th percentiles from training slices only.

    A deterministic subsample is used when the training region is large, so
    the function does not allocate a full float64 copy of the volume.
    """

    rng = np.random.default_rng(seed)
    values = []
    for z in slices:
        plane = np.asarray(ct[z]).ravel()
        take = max(1, max_samples // max(1, len(slices)))
        if len(plane) > take:
            idx = rng.choice(len(plane), size=take, replace=False)
            plane = plane[idx]
        values.append(plane)
    sample = np.concatenate(values)
    lo, hi = np.percentile(sample.astype(np.float64), [lower, upper])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        raise ValueError(f"Invalid normalization percentiles: {lo}, {hi}")
    return float(lo), float(hi)


def normalize_plane(plane: np.ndarray, lo: float, hi: float) -> np.ndarray:
    out = (plane.astype(np.float32) - lo) / (hi - lo)
    return np.clip(out, 0.0, 1.0)


def tile_starts(size: int, patch: int = PATCH_SIZE, tiles: int = 4) -> list[int]:
    """Four overlapping starts; matches the frozen CS1 tiling for 889/952."""

    if size < patch:
        raise ValueError(f"size {size} < patch {patch}")
    if tiles == 4:
        if size < 3 * patch:
            raise ValueError(
                f"4x4 tiling needs size >= 3*patch; got size={size}, patch={patch}. "
                "Use a smaller --patch-size or change the tiling."
            )
        return [0, patch, 2 * patch, size - patch]
    return [round(i * (size - patch) / (tiles - 1)) for i in range(tiles)]


@dataclass(frozen=True)
class PatchConfig:
    patch_size: int = PATCH_SIZE
    tiles_per_slice: int = TILES_PER_SLICE

    @property
    def grid(self) -> int:
        return int(round(self.tiles_per_slice ** 0.5))


class PatchDataset(Dataset):
    """All training slices, each tiled 16 times with a fixed 4x4 grid.

    The original experiment uses y starts [0, 256, 512, 633] and x starts
    [0, 256, 512, 696] for a 256 patch on an 889x952 plane.  Every training
    slice therefore contributes 16 patches per epoch.
    """

    def __init__(
        self,
        ct: np.ndarray,
        mask: np.ndarray,
        slices: range,
        lo: float,
        hi: float,
        config: PatchConfig = PatchConfig(),
    ) -> None:
        if ct.shape != mask.shape:
            raise ValueError(f"CT and mask shapes differ: {ct.shape} vs {mask.shape}")
        self.ct = ct
        self.mask = mask
        self.slices = list(slices)
        self.lo = lo
        self.hi = hi
        self.cfg = config
        n = self.cfg.grid
        self.ys = tile_starts(ct.shape[1], config.patch_size, n)
        self.xs = tile_starts(ct.shape[2], config.patch_size, n)
        if n * n != config.tiles_per_slice:
            raise ValueError("tiles_per_slice must be a perfect square")

    def __len__(self) -> int:
        return len(self.slices) * self.cfg.tiles_per_slice

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.slices[index // self.cfg.tiles_per_slice]
        tile = index % self.cfg.tiles_per_slice
        gy, gx = divmod(tile, self.cfg.grid)
        y, x = self.ys[gy], self.xs[gx]
        p = self.cfg.patch_size
        image = normalize_plane(np.asarray(self.ct[z, y : y + p, x : x + p]), self.lo, self.hi)
        target = (np.asarray(self.mask[z, y : y + p, x : x + p]) > 0).astype(np.float32)
        return (
            torch.from_numpy(image[None].copy()),
            torch.from_numpy(target[None].copy()),
        )
