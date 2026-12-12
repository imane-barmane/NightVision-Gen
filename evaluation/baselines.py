"""Références classiques : correction gamma et CLAHE, avec réglage des paramètres sur validation.

Les images sont des tableaux numpy float32 RGB dans [0, 1], forme (H, W, 3).
Les paramètres sont choisis UNIQUEMENT sur la validation (PSNR moyen), puis figés
avant toute évaluation sur le test LOL ou ExDark.
"""
import itertools

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio


def gamma_correction(img: np.ndarray, gamma: float) -> np.ndarray:
    """out = img ** gamma ; gamma < 1 éclaircit."""
    return np.clip(img, 0, 1) ** gamma


def clahe(img: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """CLAHE appliqué sur le canal L de l'espace LAB (préserve les couleurs)."""
    u8 = (np.clip(img, 0, 1) * 255).round().astype(np.uint8)
    lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB)
    eq = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    lab[..., 0] = eq.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0


def _mean_psnr(fn, pairs):
    return float(np.mean([peak_signal_noise_ratio(ref, np.clip(fn(low), 0, 1), data_range=1.0)
                          for low, ref in pairs]))


def tune_gamma(val_pairs, gammas=None):
    """val_pairs : liste de (low, reference) float [0,1]. Renvoie (meilleur gamma, table)."""
    gammas = gammas if gammas is not None else np.round(np.arange(0.2, 1.01, 0.05), 2)
    table = {float(g): _mean_psnr(lambda x, g=g: gamma_correction(x, g), val_pairs) for g in gammas}
    best = max(table, key=table.get)
    return best, table


def tune_clahe(val_pairs, clip_limits=(1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0), tiles=(4, 8, 16)):
    """Recherche en grille (clip_limit, taille de grille). Renvoie ((clip, tile), table)."""
    table = {}
    for c, t in itertools.product(clip_limits, tiles):
        table[(float(c), int(t))] = _mean_psnr(lambda x, c=c, t=t: clahe(x, c, t), val_pairs)
    best = max(table, key=table.get)
    return best, table
