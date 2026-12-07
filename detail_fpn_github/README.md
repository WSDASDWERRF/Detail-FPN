# Detail-FPN

**Full-resolution boundary compensation for volcanic-rock micro-CT segmentation.**

This repository contains a clean, standalone implementation of the Detail-FPN
model used in our CS1 experiments: a pretrained ConvNeXt-Tiny encoder, the
original FPN semantic path, and one parallel full-resolution detail branch
fused before the 1×1 classifier.

![Detail-FPN architecture](assets/architecture.png)

The detail branch adds **21,608 parameters** (5,448 in the branch and 16,160 in
the fusion block), bringing the segmentation network to **27,988,041**
parameters. The FPN semantic path and training budget are unchanged relative to
the ConvNeXt-Tiny baseline.

## What is included

- `src/detailseg/model.py` — exact Detail-FPN architecture.
- `src/detailseg/data.py` — ZYX `.npy` loading, train-only 1st/99th
  normalization, fixed splits and the 4×4 / 256² tiling used in training.
- `src/detailseg/train.py` — 100-epoch trainer with BCE + soft Dice, AdamW,
  BF16 autocast, validation every 5 epochs and earliest-best selection.
- `src/detailseg/predict.py` — sliding-window inference over a full volume.
- `src/detailseg/losses.py`, `src/detailseg/inference.py` — losses, pixel
  metrics and 4-neighbour boundary recall.
- `tests/test_model.py` — architecture, parameter-count, loss and split tests.
- `MODEL_CARD.md` — intended use, results and limitations.

This is not the full research workspace. Raw CT data, the TWS reference masks,
training checkpoints, the 12-model ensemble and the multifield solvers are not
included.

## Installation

Python ≥ 3.10 is required.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
```

For GPU training install a PyTorch build matching your CUDA driver first; see
<https://pytorch.org/get-started/locally/>. The experiments used PyTorch 2.11
with CUDA 12.8 and an RTX 5080.

## Data format

Training expects two 3-D arrays in **ZYX** order:

| file | dtype | meaning |
|---|---|---|
| `ct.npy` | `uint16` (or float) | raw CT intensity |
| `mask.npy` | `uint8` / `bool` | binary reference mask, `0/1` or `0/255` |

The default split is the frozen CS1 split: training slices `0–539`,
validation `540–579`, evaluation `580–723`. The 1st/99th intensity
percentiles are computed **from training slices only**.

If your data are TIFF stacks, convert them once:

```bash
python scripts/tiff_stack_to_npy.py --input path/to/tiffs --output data/ct.npy --dtype uint16
python scripts/tiff_stack_to_npy.py --input path/to/masks --output data/mask.npy --dtype uint8
```

The TIFF helper sorts files by the last integer in the filename and rejects
duplicate indices. It does not resample or rescale intensities.

## Training

```bash
detail-train \
  --ct data/ct.npy \
  --mask data/mask.npy \
  --out runs/detail_seed20261203 \
  --epochs 100 \
  --batch-size 16 \
  --lr 2e-4 \
  --seed 20261203
```

Or, without installing the console script:

```bash
python -m detailseg.train --ct data/ct.npy --mask data/mask.npy --out runs/detail
```

Useful smoke test (CPU, no download):

```bash
python -m detailseg.train \
  --ct data/ct.npy --mask data/mask.npy --out runs/smoke \
  --epochs 1 --max-steps 2 --no-pretrained --device cpu --workers 0
```

Each epoch covers every training slice with 16 fixed 256² tiles, i.e. 8,640
patch observations and 540 optimizer updates for the 540-slice CS1 training
region. Validation runs every five epochs; the checkpoint with the highest
pooled validation Dice is kept. Evaluation is performed only after training.

## Inference

```bash
detail-predict \
  --checkpoint runs/detail_seed20261203/best.pt \
  --ct data/ct.npy \
  --out predictions/mask.npy \
  --tiff predictions/mask.tif
```

The predictor uses 256² windows, stride 192 and probability averaging, then
thresholds at 0.5 by default. `--z-start/--z-stop` restrict the slice range.

## Results on CS1 (D-reference)

D is the TWS output `output-cs1-micro`, used as a **pseudo-reference**, not
verified human truth. Values below are three-seed means on the 144-slice
evaluation block; the evaluation region had already been explored, so this is
not a new blind test or cross-core validation.

| model | Dice | D-boundary Dice | D-boundary recall |
|---|---:|---:|---:|
| ConvNeXt-Tiny FPN | 0.8484 | 0.3865 | 0.5480 |
| **Detail-FPN** | **0.8569** | **0.4186** | **0.5740** |

The detail branch improves pooled Dice and boundary overlap, but it does **not**
consistently fix core-edge recall: over the three seeds, core-edge recall was
0.9314 / 0.9145 / 0.9019 for Detail-FPN versus 0.9286 / 0.9109 / 0.9365 for the
baseline. The gain is therefore a boundary-overlap gain, not a complete
solution to thin-structure omission. See `MODEL_CARD.md`.

## Limitations

- **Reference, not truth.** All metrics are relative to a TWS pseudo-reference;
  they are not human-annotation accuracy.
- **Single core.** CS1 is one volcanic-rock core. The 64³ windows, seeds and
  directions are not independent cores.
- **No permeability.** Full-volume transport values from the accompanying study
  are synthetic geometry-dependent proxies, not measured permeability or
  calibrated geological properties.
- **Post-hoc components are excluded.** The 12-model consensus gate and the
  full-volume analyses are evaluation-side work; they are not part of this
  model's forward pass.
- **Preprocessing matters.** The model expects normalized grayscale slices in
  the same orientation and intensity convention as training. Applying it to a
  new scanner or core is a domain-shift experiment, not a validated
  generalization result.

## Tests

```bash
python -m unittest discover -s tests -v
```

The forward-pass test requires `torchvision`; no dataset or checkpoint is
needed.

## License

No open-source license has been selected yet. Add a `LICENSE` file before
publishing the repository publicly; without one, the default is all rights
reserved.

## Citation

If you use this code, cite the accompanying manuscript once it is available.
The architecture follows ConvNeXt-Tiny and a standard FPN; the full-resolution
detail branch and fusion block are the contribution implemented here.
