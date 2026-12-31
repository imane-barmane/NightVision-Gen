"""DDPM conditionnel : schedule de bruit, diffusion directe et inverse.

Convention : les images sont dans [-1, 1]. Le conditionnement (image sombre,
éventuellement + carte d'illumination) est concaténé à x_t sur l'axe des canaux.
"""
import math

import torch
import torch.nn as nn


def linear_beta_schedule(T, beta_start=1e-4, beta_end=0.02):
    # Mise à l'échelle par 1000/T : le schedule atteint le bruit pur quel que soit T
    # (identique au schedule DDPM original pour T=1000).
    scale = 1000 / T
    return torch.linspace(beta_start * scale, beta_end * scale, T, dtype=torch.float64)


def cosine_beta_schedule(T, s=0.008):
    steps = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
    ac = f / f[0]
    return (1 - ac[1:] / ac[:-1]).clamp(1e-5, 0.999)


def extract(a: torch.Tensor, t: torch.Tensor, shape):
    """Récupère a[t] et le reshape en (B,1,1,1) pour le broadcast."""
    out = a.gather(0, t)
    return out.reshape(t.shape[0], *((1,) * (len(shape) - 1)))


class GaussianDiffusion(nn.Module):
    def __init__(self, model, timesteps=1000, schedule="linear", clip_x0=True):
        super().__init__()
        self.model = model
        self.T = timesteps
        self.clip_x0 = clip_x0

        betas = linear_beta_schedule(timesteps) if schedule == "linear" else cosine_beta_schedule(timesteps)
        alphas = 1.0 - betas
        ac = torch.cumprod(alphas, dim=0)
        ac_prev = torch.cat([torch.ones(1, dtype=torch.float64), ac[:-1]])

        def reg(name, v):
            self.register_buffer(name, v.float())

        reg("betas", betas)
        reg("alphas", alphas)
        reg("alphas_cumprod", ac)
        reg("alphas_cumprod_prev", ac_prev)
        reg("sqrt_ac", ac.sqrt())
        reg("sqrt_1m_ac", (1 - ac).sqrt())
        reg("sqrt_recip_ac", (1 / ac).sqrt())
        reg("sqrt_recipm1_ac", (1 / ac - 1).sqrt())
        # Posterior q(x_{t-1} | x_t, x_0)
        post_var = betas * (1 - ac_prev) / (1 - ac)
        reg("posterior_variance", post_var)
        reg("posterior_log_var", post_var.clamp(min=1e-20).log())
        reg("post_coef1", betas * ac_prev.sqrt() / (1 - ac))
        reg("post_coef2", (1 - ac_prev) * alphas.sqrt() / (1 - ac))

    # ---------- diffusion directe ----------
    def q_sample(self, x0, t, noise=None):
        """x_t = sqrt(ac_t) x0 + sqrt(1-ac_t) eps"""
        if noise is None:
            noise = torch.randn_like(x0)
        return extract(self.sqrt_ac, t, x0.shape) * x0 + extract(self.sqrt_1m_ac, t, x0.shape) * noise

    # ---------- prédiction du bruit ----------
    def predict_noise(self, x_t, t, cond):
        return self.model(torch.cat([x_t, cond], dim=1), t)

    def predict_x0(self, x_t, t, eps):
        """Estimation de l'image propre à partir du bruit prédit (utile pour l'Edge Loss, modèle C)."""
        return extract(self.sqrt_recip_ac, t, x_t.shape) * x_t - extract(self.sqrt_recipm1_ac, t, x_t.shape) * eps

    # ---------- entraînement ----------
    def forward(self, x0, cond, return_all=False):
        """Perte MSE sur le bruit. x0 : image de référence, cond : image sombre (+ illumination)."""
        b = x0.shape[0]
        t = torch.randint(0, self.T, (b,), device=x0.device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        eps = self.predict_noise(x_t, t, cond)
        loss = torch.mean((eps - noise) ** 2)
        if return_all:
            return loss, {"t": t, "x_t": x_t, "eps": eps, "noise": noise}
        return loss

    # ---------- diffusion inverse (DDPM ancestral) ----------
    @torch.no_grad()
    def p_sample(self, x_t, t_int, cond):
        t = torch.full((x_t.shape[0],), t_int, device=x_t.device, dtype=torch.long)
        eps = self.predict_noise(x_t, t, cond)
        x0 = self.predict_x0(x_t, t, eps)
        if self.clip_x0:
            x0 = x0.clamp(-1, 1)
        mean = extract(self.post_coef1, t, x_t.shape) * x0 + extract(self.post_coef2, t, x_t.shape) * x_t
        if t_int == 0:
            return mean
        return mean + (0.5 * extract(self.posterior_log_var, t, x_t.shape)).exp() * torch.randn_like(x_t)

    @torch.no_grad()
    def sample(self, cond, out_channels=3):
        """Échantillonnage DDPM complet (T pas) — lent, utile comme référence pour DDIM."""
        b, _, h, w = cond.shape
        x = torch.randn(b, out_channels, h, w, device=cond.device)
        for i in reversed(range(self.T)):
            x = self.p_sample(x, i, cond)
        return x.clamp(-1, 1)
