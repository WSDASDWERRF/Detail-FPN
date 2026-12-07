"""Convert a numbered TIFF stack to a ZYX .npy volume."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import tifffile


def numeric_key(path: Path) -> tuple[int, str]:
    numbers = re.findall(r"\d+", path.stem)
    if not numbers:
        raise ValueError(f"No slice index in filename: {path.name}")
    return int(numbers[-1]), path.name


def convert(indir: Path, output: Path, dtype: str) -> None:
    files = sorted(indir.glob("*.tif")) + sorted(indir.glob("*.tiff"))
    if not files:
        raise SystemExit(f"No .tif/.tiff files in {indir}")
    ordered = sorted(files, key=numeric_key)
    indices = [numeric_key(p)[0] for p in ordered]
    if len(indices) != len(set(indices)):
        raise SystemExit("Duplicate slice indices in filenames")
    if indices != list(range(indices[0], indices[0] + len(indices))):
        raise SystemExit(f"Non-contiguous slice indices: {indices[:5]} ...")

    first = tifffile.imread(ordered[0])
    volume = np.empty((len(ordered), *first.shape), dtype=np.dtype(dtype))
    for i, path in enumerate(ordered):
        plane = tifffile.imread(path)
        if plane.shape != first.shape:
            raise SystemExit(f"Shape mismatch at {path.name}: {plane.shape} vs {first.shape}")
        volume[i] = plane.astype(dtype, copy=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, volume)
    print(f"wrote {output} shape={volume.shape} dtype={volume.dtype} slices={len(ordered)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="directory of numbered TIFF slices")
    p.add_argument("--output", type=Path, required=True, help="output .npy path")
    p.add_argument("--dtype", default="uint16", choices=("uint8", "uint16", "float32"))
    args = p.parse_args()
    convert(args.input, args.output, args.dtype)


if __name__ == "__main__":
    main()
