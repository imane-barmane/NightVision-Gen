# NightVision Gen - Experimental Results

## Corrected validation protocol

- 102 full-resolution validation images.
- Native resolution: 600 x 400 pixels.
- Evaluation metrics: PSNR and SSIM.
- Direct U-Net trained from scratch on the corrected split.

## Historical diffusion experiments

Model A checkpoints were trained using the original
dataset partitions, before scene-group correction.

Historical patch-based results must not be directly
compared with the corrected full-resolution results.

## Computational resources

Google Colab with NVIDIA Tesla T4 GPU.

## Limitations

- Identified scene overlaps were corrected, but an
  exhaustive absence of scene leakage was not established.
- Diffusion Model A was not fully retrained on the
  corrected dataset partitions.
- Model C was not implemented.
- ExDark downstream detection evaluation was not performed.

Final generation results will be added when available.
