"""Carte d'illumination Retinex (sans apprentissage) et conditionnement du modèle B.

Principe Retinex : I(x) = R(x) * L(x). On estime l'illumination L comme le maximum
des canaux RGB (L0 = max_c I_c), puis on la lisse (un éclairage varie lentement dans
l'espace, contrairement à la réflectance R qui porte les contours et textures).

Choix justifié : estimation sans apprentissage -> déterministe, aucun paramètre appris,
donc aucun risque de fuite depuis LOL-test/ExDark, et la diffusion reste le seul
générateur entraîné (Retinex n'est qu'un guide).

Conventions : les images du projet sont dans [-1, 1].
"""
import math

import torch
import torch.nn.functional as F

from models.diffusion import GaussianDiffusion


def _gaussian_kernel_1d(sigma: float, device, dtype):
    radius = max(1, math.ceil(3 * sigma))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Flou gaussien séparable, bords en réflexion. x : (B, C, H, W)."""
    if sigma <= 0:
        return x
    k = _gaussian_kernel_1d(sigma, x.device, x.dtype)
    r = k.numel() // 2
    c = x.shape[1]
    kh = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    kv = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    x = F.pad(x, (r, r, 0, 0), mode="reflect")
    x = F.conv2d(x, kh, groups=c)
    x = F.pad(x, (0, 0, r, r), mode="reflect")
    return F.conv2d(x, kv, groups=c)


def estimate_illumination(low: torch.Tensor, sigma: float = 5.0) -> torch.Tensor:
    """Carte d'illumination dans [0, 1], forme (B, 1, H, W).

    low : image sombre (B, 3, H, W) dans [-1, 1].
    Étapes : retour dans [0, 1] -> max des canaux RGB -> lissage gaussien.
    """
    img = ((low + 1) / 2).clamp(0, 1)
    l0 = img.max(dim=1, keepdim=True).values
    return gaussian_blur(l0, sigma).clamp(0, 1)


def make_condition(low: torch.Tensor, use_retinex: bool = False, sigma: float = 5.0) -> torch.Tensor:
    """Construit le conditionnement du DDPM.

    Modèle A (use_retinex=False) : cond = low                      -> 3 canaux (U-Net in_channels=6)
    Modèle B (use_retinex=True)  : cond = [low, illumination]      -> 4 canaux (U-Net in_channels=7)
    L'illumination est remise dans [-1, 1] comme le reste des entrées.

    À utiliser partout de façon identique : perte d'entraînement, validation, DDIM.
    Pour une image entière à restaurer avec ddim_sample_full, appeler make_condition
    sur l'image complète (pas patch par patch) puis la passer comme cond_full.
    """
    if not use_retinex:
        return low
    illum = estimate_illumination(low, sigma) * 2 - 1
    return torch.cat([low, illum], dim=1)


def visualize_illumination(low: torch.Tensor, high: torch.Tensor = None, sigma: float = 5.0,
                           path: str = "illumination_check.png", max_images: int = 4):
    """Figure de contrôle : image sombre | illumination | (référence). Sauvegarde un PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(low.shape[0], max_images)
    illum = estimate_illumination(low[:n], sigma)
    cols = 3 if high is not None else 2
    fig, axes = plt.subplots(n, cols, figsize=(3.2 * cols, 3.2 * n), squeeze=False)
    to_img = lambda t: ((t + 1) / 2).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    for i in range(n):
        axes[i][0].imshow(to_img(low[i])); axes[i][0].set_title("Image sombre")
        axes[i][1].imshow(illum[i, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=illum[i].max().item() + 1e-6)
        axes[i][1].set_title(f"Illumination (σ={sigma})")
        if high is not None:
            axes[i][2].imshow(to_img(high[i])); axes[i][2].set_title("Référence")
        for a in axes[i]:
            a.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)
    return path


class RetinexConditionedDiffusion(GaussianDiffusion):
    """Modèle B : identique à GaussianDiffusion, mais construit lui-même le conditionnement
    [image sombre, illumination] à partir de l'image sombre seule.

    Avantage : la boucle d'entraînement du modèle A (train_model, validate) fonctionne
    SANS modification, car elle appelle toujours `diffusion(high, low)`.
    Le U-Net doit avoir in_channels=7.

    Pour générer, passer le conditionnement complet à DDIM :
        ddim_sample(diffusion, make_condition(low, True, sigma), ...)
    """

    def __init__(self, model, sigma: float = 5.0, **kwargs):
        super().__init__(model, **kwargs)
        self.sigma = sigma

    def forward(self, x0, low, **kwargs):
        return super().forward(x0, make_condition(low, True, self.sigma), **kwargs)
