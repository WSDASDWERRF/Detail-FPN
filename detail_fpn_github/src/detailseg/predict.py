"""Run a trained Detail-FPN checkpoint over a full CT volume."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .data import load_volume
from .inference import predict_slice
from .model import build_model


def predict(args: argparse.Namespace) -> None:
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    lo, hi = checkpoint["normalization"]
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    ct = load_volume(args.ct)
    z0 = 0 if args.z_start is None else args.z_start
    z1 = len(ct) if args.z_stop is None else args.z_stop
    if not 0 <= z0 < z1 <= len(ct):
        raise ValueError(f"Invalid z range [{z0}, {z1}) for {len(ct)} slices")

    mask = np.zeros((z1 - z0, *ct.shape[1:]), dtype=np.uint8)
    for out_z, z in enumerate(range(z0, z1)):
        prob = predict_slice(
            model, np.asarray(ct[z]), lo, hi,
            patch_size=args.patch_size, stride=args.stride,
            device=device, amp=not args.no_amp,
        )
        mask[out_z] = (prob >= args.threshold).astype(np.uint8)
        if args.verbose:
            print(f"{out_z + 1}/{z1 - z0} z={z} foreground={int(mask[out_z].sum())}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, mask)
    print(f"saved {out} shape={mask.shape} dtype={mask.dtype}")
    if args.tiff:
        import tifffile

        tifffile.imwrite(args.tiff, mask * 255, photometric="minisblack")
        print(f"saved {args.tiff}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Predict a binary mask with a Detail-FPN checkpoint.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--ct", required=True, help="3-D uint16 CT .npy in ZYX order")
    p.add_argument("--out", required=True, help="output .npy mask path")
    p.add_argument("--tiff", default=None, help="optional output TIFF stack (0/255)")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--patch-size", type=int, default=256)
    p.add_argument("--stride", type=int, default=192)
    p.add_argument("--z-start", type=int, default=None)
    p.add_argument("--z-stop", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--verbose", action="store_true")
    return p


def main() -> None:
    predict(build_parser().parse_args())


if __name__ == "__main__":
    main()
