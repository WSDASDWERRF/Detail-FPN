# Model Card — Detail-FPN

## Overview

- **Model:** ConvNeXt-Tiny encoder + FPN semantic path + one full-resolution
  detail branch fused before the 1×1 classifier.
- **Input:** single-channel normalized CT patch, `[B, 1, H, W]`,
  `H, W` divisible by 4.
- **Output:** binary foreground logits at full resolution.
- **Parameters:** 27,988,041 (21,608 more than the matched ConvNeXt-Tiny FPN).
- **Training budget:** 100 complete epochs; 8,640 patches/epoch; effective
  batch 16; AdamW, learning rate 2e-4, weight decay 0.01; BCE + soft Dice.
- **Inference:** 256² sliding windows, stride 192, probability averaging,
  threshold 0.5.

## Intended use

Research on thin-structure segmentation in volcanic-rock micro-CT, especially
the boundary and core-edge errors hidden by pooled Dice. The model is intended
for controlled comparisons against the matched ConvNeXt-Tiny FPN baseline.

## Out-of-scope use

- Clinical or operational decision-making.
- Estimating permeability, fracture aperture, or reservoir properties.
- Treating the TWS reference as verified human truth.
- Cross-core or cross-scanner deployment without new validation.

## Data and reference

The CS1 study used 724 slices of `889 × 952` voxels. Training used slices
`0–539`, validation `540–579`, and evaluation `580–723`. The reference D is the
TWS output `output-cs1-micro`; it is a pseudo-reference, not an independent
human annotation. The evaluation region had already been explored and is not a
new blind test.

## Results (D-reference, CS1)

Three-seed means on the 144-slice evaluation block:

| Metric | ConvNeXt-Tiny FPN | Detail-FPN |
|---|---:|---:|
| Dice | 0.8484 | 0.8569 |
| D-boundary Dice | 0.3865 | 0.4186 |
| D-boundary recall | 0.5480 | 0.5740 |

Per-seed core-edge recall:

| Seed | Baseline | Detail-FPN |
|---|---:|---:|
| 20261203 | 0.9286 | 0.9314 |
| 20261204 | 0.9109 | 0.9145 |
| 20261205 | 0.9365 | 0.9019 |

The detail branch improves pooled Dice and boundary overlap, but core-edge
recall is not consistently improved: the third seed regresses. The result is a
boundary-overlap gain, not a complete fix for thin-structure omission.

## Limitations

- **Pseudo-reference:** all metrics are relative to TWS D, not human truth.
- **Single core:** three seeds and multiple directions are not independent
  cores.
- **No physical calibration:** full-volume transport in the accompanying work
  is a synthetic proxy, not measured permeability.
- **Domain shift:** zero-shot use on other cores/scanners is unsupported; a
  separate cross-core evaluation found substantial degradation.
- **Post-hoc gate excluded:** the 12-source consensus gate is an evaluation
  component, not part of this model.

## Ethical and environmental notes

The model operates on rock imagery, not people. Training used one RTX 5080;
the frozen experiment used 100 epochs per seed. Users should report compute and
data provenance with any reuse.
