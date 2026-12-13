"""Échantillonnage DDIM + inférence par patches pour reconstruire des images complètes."""
import torch


def _randn(shape, device, generator=None, dtype=torch.float32):
    """Bruit gaussien robuste au device : si le generator vit sur un autre device que
    `device` (ex. generator CPU + modèle GPU), le bruit est tiré sur le device du
    generator puis déplacé, au lieu de lever une erreur. Sans generator : RNG global."""
    if generator is None:
        return torch.randn(shape, device=device, dtype=dtype)
    return torch.randn(shape, device=generator.device, dtype=dtype, generator=generator).to(device)


def ddim_timesteps(T, steps):
    """Sous-séquence uniforme de pas, de T-1 à 0."""
    ts = torch.linspace(0, T - 1, steps).round().long()
    return ts.flip(0).tolist()


def _ddim_update(diff, x_t, eps, t, t_prev, eta, clip=True, generator=None):
    ac_t = diff.alphas_cumprod[t]
    ac_prev = diff.alphas_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=x_t.device)
    x0 = (x_t - (1 - ac_t).sqrt() * eps) / ac_t.sqrt()
    if clip:
        x0 = x0.clamp(-1, 1)
        eps = (x_t - ac_t.sqrt() * x0) / (1 - ac_t).sqrt()  # eps cohérent avec x0 clippé
    sigma = eta * ((1 - ac_prev) / (1 - ac_t)).sqrt() * (1 - ac_t / ac_prev).sqrt()
    dir_xt = (1 - ac_prev - sigma ** 2).clamp(min=0).sqrt() * eps
    noise = sigma * _randn(x_t.shape, x_t.device, generator, x_t.dtype) if eta > 0 else 0.0
    return ac_prev.sqrt() * x0 + dir_xt + noise


@torch.no_grad()
def ddim_sample(diff, cond, steps=50, eta=0.0, out_channels=3, generator=None):
    """DDIM sur des patches (B, C, H, W). eta=0 : déterministe (à partir du bruit initial)."""
    b, _, h, w = cond.shape
    x = _randn((b, out_channels, h, w), cond.device, generator)
    ts = ddim_timesteps(diff.T, steps)
    for i, t in enumerate(ts):
        t_prev = ts[i + 1] if i + 1 < len(ts) else -1
        tt = torch.full((b,), t, device=cond.device, dtype=torch.long)
        eps = diff.predict_noise(x, tt, cond)
        x = _ddim_update(diff, x, eps, t, t_prev, eta, clip=diff.clip_x0, generator=generator)
    return x.clamp(-1, 1)


def _positions(size, patch, stride):
    pos = list(range(0, max(size - patch, 0) + 1, stride))
    if pos[-1] + patch < size:
        pos.append(size - patch)
    return pos


def _window(patch, device):
    """Fenêtre de Hann 2D (poids minimum > 0) pour fondre les patches sans coutures."""
    w1 = torch.hann_window(patch, periodic=False, device=device).clamp(min=1e-2)
    return (w1[:, None] * w1[None, :])[None, None]


@torch.no_grad()
def ddim_sample_full(diff, cond_full, patch=128, stride=64, steps=50, eta=0.0,
                     out_channels=3, batch_size=16, generator=None):
    """Restaure une image complète (1, C, H, W) avec un modèle entraîné sur des patches.

    À chaque pas DDIM, le bruit est prédit sur tous les patches qui se chevauchent,
    fusionné par moyenne pondérée (fenêtre de Hann) sur l'image entière, puis la mise
    à jour DDIM est faite globalement. Les patches restent ainsi cohérents entre eux
    (pas de coutures), contrairement à une restauration indépendante patch par patch.
    L'image doit avoir H, W >= patch.
    """
    _, _, H, W = cond_full.shape
    assert H >= patch and W >= patch, "image plus petite que le patch"
    dev = cond_full.device
    coords = [(y, x) for y in _positions(H, patch, stride) for x in _positions(W, patch, stride)]
    win = _window(patch, dev)

    x = _randn((1, out_channels, H, W), dev, generator)
    ts = ddim_timesteps(diff.T, steps)
    for i, t in enumerate(ts):
        t_prev = ts[i + 1] if i + 1 < len(ts) else -1
        eps_acc = torch.zeros_like(x)
        w_acc = torch.zeros(1, 1, H, W, device=dev)
        for s in range(0, len(coords), batch_size):
            chunk = coords[s:s + batch_size]
            xp = torch.cat([x[:, :, y:y + patch, xx:xx + patch] for y, xx in chunk])
            cp = torch.cat([cond_full[:, :, y:y + patch, xx:xx + patch] for y, xx in chunk])
            tt = torch.full((len(chunk),), t, device=dev, dtype=torch.long)
            ep = diff.predict_noise(xp, tt, cp)
            for k, (y, xx) in enumerate(chunk):
                eps_acc[:, :, y:y + patch, xx:xx + patch] += ep[k:k + 1] * win
                w_acc[:, :, y:y + patch, xx:xx + patch] += win
        eps = eps_acc / w_acc
        x = _ddim_update(diff, x, eps, t, t_prev, eta, clip=diff.clip_x0, generator=generator)
    return x.clamp(-1, 1)
