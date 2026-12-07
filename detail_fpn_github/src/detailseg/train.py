"""Train the Detail-FPN model on a ZYX CT volume and binary mask."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PatchConfig, PatchDataset, fixed_splits, load_volume, train_percentiles
from .inference import boundary_recall, predict_slice
from .losses import bce_dice_loss, dice_from_counts, iou_from_counts, precision_from_counts
from .model import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_slices(
    model: torch.nn.Module,
    ct: np.ndarray,
    mask: np.ndarray,
    slices: range,
    lo: float,
    hi: float,
    *,
    patch_size: int,
    stride: int,
    device: torch.device,
    amp: bool,
    threshold: float = 0.5,
) -> dict[str, float | int | None]:
    tp = fp = fn = tn = 0
    boundary_scores: list[float] = []
    for z in slices:
        prob = predict_slice(
            model, np.asarray(ct[z]), lo, hi,
            patch_size=patch_size, stride=stride, device=device, amp=amp,
        )
        pred = prob >= threshold
        truth = np.asarray(mask[z]) > 0
        tp += int((pred & truth).sum())
        fp += int((pred & ~truth).sum())
        fn += int((~pred & truth).sum())
        tn += int((~pred & ~truth).sum())
        boundary_scores.append(boundary_recall(prob, truth, threshold))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "dice": dice_from_counts(tp, fp, fn),
        "iou": iou_from_counts(tp, fp, fn),
        "precision": precision_from_counts(tp, fp),
        "recall": float(tp / (tp + fn)) if (tp + fn) else 1.0,
        "boundary_recall": float(np.mean(boundary_scores)) if boundary_scores else None,
        "slices": len(list(slices)),
    }


def train(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    ct = load_volume(args.ct)
    mask = load_volume(args.mask)
    splits = fixed_splits(len(ct), args.val_slices, args.test_slices)
    lo, hi = train_percentiles(ct, splits["train"], seed=args.seed)
    print(f"volume={ct.shape} train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")
    print(f"normalization: 1st/99th percentile of train = {lo:.6f} / {hi:.6f}")

    config = PatchConfig(patch_size=args.patch_size, tiles_per_slice=args.tiles_per_slice)
    train_set = PatchDataset(ct, mask, splits["train"], lo, hi, config)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=args.workers > 0,
    )

    model = build_model(pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    use_amp = device.type == "cuda" and not args.no_amp
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_dice = -1.0
    best_path = out_dir / "best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        total, count = 0.0, 0
        steps = 0
        for image, target in loader:
            image = image.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(image)
                loss = bce_dice_loss(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach())
            count += 1
            steps += 1
            if args.max_steps and steps >= args.max_steps:
                break
        train_loss = total / max(count, 1)
        print(f"epoch {epoch:03d} loss={train_loss:.6f} steps={steps}")

        if epoch % args.val_every == 0 or epoch == args.epochs:
            metrics = evaluate_slices(
                model, ct, mask, splits["val"], lo, hi,
                patch_size=args.patch_size, stride=args.stride,
                device=device, amp=use_amp,
            )
            print(f"  val dice={metrics['dice']:.6f} iou={metrics['iou']:.6f} "
                  f"boundary_recall={metrics['boundary_recall']:.6f}")
            if metrics["dice"] > best_dice:
                best_dice = float(metrics["dice"])
                torch.save(
                    {
                        "model": model.state_dict(),
                        "normalization": [lo, hi],
                        "args": vars(args),
                        "epoch": epoch,
                        "val_metrics": metrics,
                    },
                    best_path,
                )
                print(f"  saved {best_path}")

    if not best_path.exists():
        torch.save({"model": model.state_dict(), "normalization": [lo, hi], "args": vars(args)}, best_path)

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    test_metrics = evaluate_slices(
        model, ct, mask, splits["test"], lo, hi,
        patch_size=args.patch_size, stride=args.stride, device=device, amp=use_amp,
    )
    print("test:", json.dumps(test_metrics, indent=2))
    (out_dir / "test_metrics.json").write_text(
        json.dumps({"test": test_metrics, "normalization": [lo, hi], "splits": {
            "train": [splits["train"].start, splits["train"].stop - 1],
            "val": [splits["val"].start, splits["val"].stop - 1],
            "test": [splits["test"].start, splits["test"].stop - 1],
        }}, indent=2),
        encoding="utf-8",
    )
    return test_metrics


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Detail-FPN on a ZYX CT volume and binary mask.")
    p.add_argument("--ct", required=True, help="3-D uint16 CT .npy in ZYX order")
    p.add_argument("--mask", required=True, help="3-D binary 0/1 or 0/255 mask .npy in ZYX order")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--val-slices", type=int, default=40)
    p.add_argument("--test-slices", type=int, default=144)
    p.add_argument("--patch-size", type=int, default=256)
    p.add_argument("--stride", type=int, default=192)
    p.add_argument("--tiles-per-slice", type=int, default=16)
    p.add_argument("--val-every", type=int, default=5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-pretrained", action="store_true", help="do not download ImageNet weights")
    p.add_argument("--no-amp", action="store_true", help="disable BF16 autocast")
    p.add_argument("--max-steps", type=int, default=0, help="limit batches per epoch for smoke tests")
    return p


def main() -> None:
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
