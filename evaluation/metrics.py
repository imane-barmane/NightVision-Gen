"""Métriques d'évaluation NightVision Gen.
Convention : images float32 RGB (H, W, 3) dans [0, 1]. data_range = 1.0.
Protocole identique aux évaluations historiques (skimage, moyenne par image)."""
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.color import rgb2lab, deltaE_ciede2000


def to_unit(t):
    """Tenseur [-1,1] (C,H,W) -> numpy float32 (H,W,3) dans [0,1]."""
    return ((t.detach().float().cpu() + 1) / 2).clamp(0, 1).permute(1, 2, 0).numpy().astype(np.float32)


def psnr(ref, pred):
    return float(peak_signal_noise_ratio(ref, pred, data_range=1.0))


def ssim(ref, pred):
    return float(structural_similarity(ref, pred, channel_axis=2, data_range=1.0))


def mae(ref, pred):
    return float(np.abs(ref - pred).mean())


def rmse(ref, pred):
    return float(np.sqrt(((ref - pred) ** 2).mean()))


def saturation_rate(img, thr=0.99):
    """Part de pixels dont au moins un canal dépasse thr (zones surexposées)."""
    return float((img.max(axis=2) >= thr).mean())


def color_errors(ref, pred):
    """deltaE2000 moyen, angle RGB moyen (degrés), décalage moyen par canal (pred - ref)."""
    de = float(deltaE_ciede2000(rgb2lab(ref), rgb2lab(pred)).mean())
    a, b = ref.reshape(-1, 3), pred.reshape(-1, 3)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)
    ang = float(np.degrees(np.arccos(np.clip(cos, -1, 1))).mean())
    shift = (pred.mean((0, 1)) - ref.mean((0, 1)))
    return {"delta_e": de, "angle_deg": ang,
            "shift_r": float(shift[0]), "shift_g": float(shift[1]), "shift_b": float(shift[2])}


class LPIPSMeter:
    """LPIPS (AlexNet préentraîné GELÉ) : outil d'évaluation uniquement, jamais utilisé à l'entraînement."""
    def __init__(self, device="cuda"):
        import lpips
        self.device = device
        self.net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, ref, pred):
        f = lambda x: (torch.from_numpy(x).permute(2, 0, 1)[None] * 2 - 1).to(self.device)
        return float(self.net(f(ref), f(pred)).item())


def all_metrics(ref, pred, lpips_meter=None):
    """Toutes les métriques d'une paire (ref, pred) en [0,1]."""
    out = {"psnr": psnr(ref, pred), "ssim": ssim(ref, pred), "mae": mae(ref, pred),
           "rmse": rmse(ref, pred), "sat_pred": saturation_rate(pred), "sat_ref": saturation_rate(ref)}
    out.update(color_errors(ref, pred))
    out["lpips"] = lpips_meter(ref, pred) if lpips_meter is not None else float("nan")
    return out


# ---------- Bootstrap apparié par image (les graines d'une image restent groupées) ----------
def _per_image(df, col, image_col="image_index"):
    return df.groupby(image_col)[col].mean().sort_index()


def bootstrap_ci(df, col, image_col="image_index", n_boot=10000, seed=0, alpha=0.05):
    """IC 95 % de la moyenne : on ré-échantillonne les IMAGES (moyenne des graines d'abord)."""
    v = _per_image(df, col, image_col).to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    m = v[idx].mean(1)
    return {"mean": float(v.mean()), "std_images": float(v.std(ddof=1)),
            "ci_low": float(np.quantile(m, alpha / 2)), "ci_high": float(np.quantile(m, 1 - alpha / 2))}


def paired_bootstrap_diff(df_a, df_b, col, image_col="image_index", n_boot=10000, seed=0, alpha=0.05):
    """Différence A - B, appariée par image (mêmes images tirées pour A et B)."""
    a, b = _per_image(df_a, col, image_col), _per_image(df_b, col, image_col)
    assert (a.index == b.index).all(), "Images différentes entre A et B"
    d = (a - b).to_numpy()
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return {"diff_mean": float(d.mean()), "ci_low": float(np.quantile(m, alpha / 2)),
            "ci_high": float(np.quantile(m, 1 - alpha / 2)), "frac_images_A_better": float((d > 0).mean())}
