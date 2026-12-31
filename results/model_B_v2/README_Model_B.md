# NightVision-Gen: Model B Delivery

## 1. Overview

Model B is a Retinex-conditioned Denoising Diffusion Probabilistic Model
(DDPM) developed for low-light image enhancement.

The model uses a U-Net noise predictor conditioned on:
- A low-light RGB image.
- A non-learned Retinex illumination map.

The illumination map is estimated using the maximum RGB channel
followed by Gaussian smoothing (sigma = 5).

All experiments were conducted on Kaggle using an NVIDIA Tesla T4 GPU.

## 2. Dataset

The corrected V2 dataset partitions were used consistently.

| Partition | Image pairs |
|---|---:|
| Training | 855 |
| Validation | 102 |
| Test | 115 |

The partitions combine LOL-v1 and LOL-v2 images.

Dataset integrity was verified using SHA-256 checksums.

Partition files are available in:
`configs/splits_corrected_v2/`

The test partition was reserved for final evaluation.

## 3. Training Configuration

| Parameter | Value |
|---|---|
| Model | Conditional DDPM + Retinex |
| Training iterations | 20,000 |
| Patch size | 128 x 128 |
| Training batch size | 8 |
| Optimizer | AdamW |
| Learning rate | 2e-4 |
| Weight decay | 1e-4 |
| U-Net base channels | 64 |
| Channel multipliers | (1, 2, 4, 4) |
| Residual blocks per level | 2 |
| Attention resolution | 16 x 16 |
| Diffusion timesteps | 1,000 |
| Noise schedule | Linear |
| EMA decay | 0.995 |
| Gradient clipping | 1.0 |
| Mixed precision | FP16 |
| Random seed | 42 |
| GPU | NVIDIA Tesla T4 |

Training checkpoints were retained at regular intervals.

The total recorded training duration was approximately 1.51 hours.

## 4. Checkpoint Selection

Although training noise-prediction MSE decreased, validation
restoration PSNR degraded as training progressed.

The EMA checkpoint at 2,000 iterations was selected according
to validation PSNR.

On the 102-image validation set:

| Checkpoint | PSNR (dB) | SSIM |
|---|---:|---:|
| 2,000 | 14.6001 | 0.5874 |
| 4,000 | 14.2242 | 0.6602 |

The 2,000-step checkpoint achieved the highest PSNR among these
two checkpoints evaluated on the complete validation set.

Other checkpoints were screened using eight fixed validation patches.

Selected checkpoint:
`checkpoints/model_B_step_2000.pt`

EMA weights are stored in the `ema_state_dict` checkpoint field.

## 5. DDIM Sampling Comparison

Both configurations were evaluated on 102 complete validation images.

| DDIM steps | PSNR (dB) | SSIM | Seconds/image |
|---|---:|---:|---:|
| 25 | 14.6001 | 0.5874 | 14.2216 |
| 50 | 14.5429 | 0.5677 | 28.4315 |

DDIM with 25 steps was selected because it achieved slightly
better restoration metrics while requiring approximately half
the inference time.

Final inference settings:
- DDIM steps: 25
- Eta: 0
- Patch size: 128
- Stride: 64
- Inference patch batch size: 32
- Retinex sigma: 5

## 6. Inference Optimization

Inference patch batch sizes 8, 16 and 32 were compared on one
400 x 600 image.

| Batch size | Time (s) | Peak allocated GPU memory (GB) |
|---|---:|---:|
| 8 | 14.2894 | 0.4588 |
| 16 | 14.1453 | 0.7984 |
| 32 | 13.6339 | 1.4680 |

Batch size 32 was selected as the fastest tested configuration.

This benchmark is based on a single image and should not be
interpreted as a full-dataset performance comparison.

## 7. Retinex Ablation

An inference-time conditioning ablation was performed on ten
validation images using the same trained model weights.

| Conditioning | PSNR (dB) | SSIM |
|---|---:|---:|
| Original Retinex, sigma=5 | 15.0498 | 0.6751 |
| Constant illumination channel | 9.0451 | 0.1150 |
| Retinex without smoothing | 15.0478 | 0.6689 |

Replacing the illumination map with a constant substantially
degraded restoration performance.

Removing Gaussian smoothing produced relatively small changes.

This experiment evaluates sensitivity to conditioning at inference
time. It does not replace an independently trained no-Retinex model.

## 8. Multi-Seed Evaluation

Five random seeds were evaluated on ten fixed validation images:
42, 123, 2024, 3407 and 7777.

| Metric | Mean | 95% confidence interval |
|---|---:|---|
| PSNR (dB) | 14.7204 | [14.4485, 14.9923] |
| SSIM | 0.6669 | [0.6549, 0.6788] |

Confidence intervals were calculated using a Student t interval
over the five per-seed means.

These intervals quantify uncertainty associated with the sampling
seed for the ten fixed images. They do not represent uncertainty
over the entire dataset.

## 9. Final Test Evaluation

The selected EMA checkpoint was evaluated on all 115 test images.

| Metric | Result |
|---|---:|
| PSNR (dB) | 14.2034 |
| SSIM | 0.5792 |
| LPIPS (AlexNet) | 0.5755 |
| RGB MAE | 0.1679 |
| Mean Delta E76 | 26.5438 |
| Saturated channel values (%) | 0.1699 |
| Mean inference time (s/image) | 13.4323 |

PSNR and SSIM were computed on complete restored images.
LPIPS used the AlexNet-based perceptual metric.

Saturation was defined as the percentage of channel values
within 0.01 of either end of the normalized [0,1] range.

## 10. ExDark Object Detection Evaluation

A preliminary evaluation was conducted on 24 annotated ExDark
images, with 91 ground-truth bounding boxes.

YOLOv8n pretrained on COCO was used as a frozen detector.

The same detector and evaluation protocol were applied before
and after restoration.

| Metric | Original | Restored |
|---|---:|---:|
| Precision | 0.6504 | 0.4502 |
| Recall | 0.3938 | 0.1453 |
| mAP@0.5 | 0.4112 | 0.1654 |
| mAP@0.5:0.95 | 0.2057 | 0.0801 |
| NIQE | 3.5463 | 4.5588 |

Detection performance decreased after restoration on this subset.

NIQE also increased, indicating less favorable natural-image
statistics under this no-reference metric.

These results are exploratory and should not be generalized to
the complete ExDark dataset.

## 11. File Organization

- `checkpoints/`: Model checkpoints including EMA weights.
- `training/`: Training history and model source files.
- `evaluation/`: Validation, test, ablation, multi-seed and ExDark CSV files.
- `figures/`: Training curves, Retinex maps and qualitative results.
- `notebooks/`: Kaggle notebook source.
- `configs/splits_corrected_v2/`: Corrected dataset partitions.
- `documentation/`: File inventory and supporting documentation.

## 12. Reproducibility Notes

The original experiments were performed on Kaggle.

The notebook contains the training and evaluation workflow.

Input datasets must be mounted through Kaggle inputs.

The source code uses the following principal modules:
- `models/unet.py`
- `models/diffusion.py`
- `models/ddim.py`
- `models/retinex.py`
- `data/dataset.py`

For inference:
1. Instantiate the U-Net with seven input channels.
2. Initialize Retinex-conditioned Gaussian diffusion.
3. Load the selected checkpoint's EMA state dictionary.
4. Construct the Retinex conditioning map from the low-light image.
5. Restore complete images using DDIM patch-based inference.

No additional training is required to reproduce inference
with the provided checkpoint.

## 13. Limitations

- Restoration quality degraded at later training checkpoints.
- Inference-time ablation does not establish the performance
  of an independently trained model without Retinex.
- Multi-seed confidence intervals use only ten fixed images.
- ExDark detection results are based on a 24-image subset.
- Restored ExDark images exhibited visible color artifacts.
- Improved low-light restoration metrics do not necessarily
  imply improved downstream object detection.

## 14. Delivery Status

Model B training and its principal evaluation experiments are complete.

Final integration with Models A and C, baseline comparisons,
and the IEEE manuscript is coordinated separately.

