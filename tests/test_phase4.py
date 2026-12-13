"""Tests Phase 4 : carte d'illumination, modèle B (7 canaux), gamma/CLAHE."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from models.unet import UNet
from models.diffusion import GaussianDiffusion
from models.ddim import ddim_sample, ddim_sample_full
from models.retinex import (estimate_illumination, make_condition, gaussian_blur,
                            visualize_illumination, RetinexConditionedDiffusion)
from evaluation.baselines import gamma_correction, clahe, tune_gamma, tune_clahe


def synthetic_pair(seed=0, size=96):
    """Scène synthétique + version sombre (référence * 0.1 avec gradient d'éclairage)."""
    rng = np.random.default_rng(seed)
    ref = np.clip(rng.random((size, size, 3)) * 0.5 + 0.25, 0, 1).astype(np.float32)
    ref = np.stack([cv2_blur(ref[..., c]) for c in range(3)], -1)
    grad = np.linspace(0.05, 0.2, size, dtype=np.float32)[None, :, None]
    return (ref * grad).astype(np.float32), ref


def cv2_blur(x):
    import cv2
    return cv2.GaussianBlur(x, (0, 0), 3)


def test_all():
    torch.manual_seed(0)

    # 1. illumination : forme, plage, lissage, max RGB
    low = torch.rand(2, 3, 128, 128) * 0.2 - 1  # image très sombre dans [-1, -0.6]
    il = estimate_illumination(low, sigma=5.0)
    assert il.shape == (2, 1, 128, 128) and il.min() >= 0 and il.max() <= 1
    raw = ((low + 1) / 2).max(1, keepdim=True).values
    assert il.std() < raw.std(), "la carte doit être plus lisse que le max RGB brut"
    ones = torch.ones(1, 1, 32, 32)
    assert torch.allclose(gaussian_blur(ones, 3.0), ones, atol=1e-5), "flou : la constante doit être conservée"
    print("illumination OK | std brut %.4f -> lissé %.4f" % (raw.std(), il.std()))

    # 2. conditionnement A (3 canaux) vs B (4 canaux, dans [-1, 1])
    assert make_condition(low, False).shape[1] == 3
    cb = make_condition(low, True)
    assert cb.shape == (2, 4, 128, 128) and cb.min() >= -1 and cb.max() <= 1
    print("conditionnement A/B OK", tuple(cb.shape))

    # 3. modèle B de bout en bout : perte, gradients, DDIM, image entière
    net = UNet(in_channels=7, base_ch=16, ch_mults=(1, 2, 2, 2), num_res_blocks=1)
    diff = GaussianDiffusion(net, timesteps=100)
    high = torch.rand(2, 3, 128, 128) * 2 - 1
    loss = diff(high, make_condition(low, True))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    net.eval()
    out = ddim_sample(diff, make_condition(low, True), steps=5)
    assert out.shape == (2, 3, 128, 128)
    full = torch.rand(1, 3, 200, 300) * 2 - 1
    out_full = ddim_sample_full(diff, make_condition(full, True), patch=128, stride=64, steps=3)
    assert out_full.shape == (1, 3, 200, 300)
    print("modèle B (7 canaux) OK : perte %.3f, gradients, DDIM, image entière" % loss.item())

    # 3b. RetinexConditionedDiffusion : même appel que le modèle A, diffusion(high, low)
    netb = UNet(in_channels=7, base_ch=16, ch_mults=(1, 2, 2, 2), num_res_blocks=1)
    db = RetinexConditionedDiffusion(netb, sigma=5.0, timesteps=100)
    lb = db(high, low)
    assert lb.dim() == 0 and torch.isfinite(lb)
    lb.backward()
    print("RetinexConditionedDiffusion OK : diffusion(high, low) -> perte %.3f" % lb.item())

    # 4. figure de contrôle
    path = visualize_illumination(low, high, path=os.path.join(os.path.dirname(__file__), "illumination_check.png"))
    assert os.path.getsize(path) > 1000
    print("figure de contrôle OK")

    # 5. gamma / CLAHE : formes, plages, réglage
    pairs = [synthetic_pair(s) for s in range(4)]
    d, r = pairs[0]
    assert gamma_correction(d, 0.4).shape == d.shape and clahe(d).shape == d.shape
    assert clahe(d).min() >= 0 and clahe(d).max() <= 1
    raw_psnr = np.mean([__import__("skimage.metrics", fromlist=["x"]).peak_signal_noise_ratio(rf, dk, data_range=1.0) for dk, rf in pairs])
    best_g, tg = tune_gamma(pairs)
    best_c, tc = tune_clahe(pairs, clip_limits=(2.0, 8.0), tiles=(8,))
    print(f"PSNR brut {raw_psnr:.2f} | gamma* = {best_g} ({tg[best_g]:.2f} dB) | CLAHE* = {best_c} ({tc[best_c]:.2f} dB)")
    assert tg[best_g] > raw_psnr and best_g < 1.0


if __name__ == "__main__":
    test_all()
    print("TOUS LES TESTS PHASE 4 PASSENT")
