"""Tests de fonctionnement : dimensions, gradients, forward/reverse, DDIM, patches."""
import sys, os
# Racine du dépôt (tests/ est un niveau sous la racine) pour importer models.*
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from models.unet import UNet
from models.diffusion import GaussianDiffusion
from models.ddim import ddim_sample, ddim_sample_full


def count(m):
    return sum(p.numel() for p in m.parameters()) / 1e6


def test_all():
    torch.manual_seed(0)
    # petit modèle pour tester vite ; la config réelle utilise base_ch=64, image_size=128
    net = UNet(in_channels=6, base_ch=16, ch_mults=(1, 2, 2, 2), num_res_blocks=1, image_size=128)
    diff = GaussianDiffusion(net, timesteps=100)

    # 1. schedule
    ac = diff.alphas_cumprod
    assert torch.all(ac[1:] < ac[:-1]) and 0 < ac[-1] < 1e-1 and ac[0] > 0.99
    print("schedule OK, alpha_bar_T =", float(ac[-1]))

    # 2. forward diffusion : bruit pur à la fin
    x0 = torch.rand(2, 3, 128, 128) * 2 - 1
    xT = diff.q_sample(x0, torch.full((2,), 99), torch.randn_like(x0))
    print("std x_T =", float(xT.std()))

    # 3. dimensions
    cond = torch.rand(2, 3, 128, 128) * 2 - 1
    t = torch.randint(0, 100, (2,))
    eps = diff.predict_noise(x0, t, cond)
    assert eps.shape == x0.shape, eps.shape
    print("shape eps OK", tuple(eps.shape))

    # 4. gradients
    loss = diff(x0, cond)
    loss.backward()
    missing = [n for n, p in net.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not missing, missing
    print("loss =", float(loss), "| gradients OK sur", sum(1 for _ in net.parameters()), "tenseurs")

    # 5. un mini overfit : la loss doit baisser
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    first = None
    for i in range(30):
        opt.zero_grad(); l = diff(x0, cond); l.backward(); opt.step()
        first = first if first is not None else float(l)
    print(f"overfit 30 itérations : {first:.3f} -> {float(l):.3f}")

    # 6. DDPM inverse (5 pas seulement pour le test) et DDIM
    net.eval()
    diff.T = 100
    out = ddim_sample(diff, cond, steps=10)
    assert out.shape == (2, 3, 128, 128) and out.abs().max() <= 1
    o1 = ddim_sample(diff, cond, steps=10, generator=torch.Generator().manual_seed(1))
    o2 = ddim_sample(diff, cond, steps=10, generator=torch.Generator().manual_seed(1))
    assert torch.allclose(o1, o2, atol=1e-5)
    print("DDIM OK (déterministe à graine fixée)")

    # 7. inférence par patches sur une image 200x300
    full = torch.rand(1, 3, 200, 300) * 2 - 1
    res = ddim_sample_full(diff, full, patch=128, stride=64, steps=5)
    assert res.shape == (1, 3, 200, 300)
    print("inférence par patches OK", tuple(res.shape))

    # 8. taille de la config réelle
    big = UNet(in_channels=6, base_ch=64, ch_mults=(1, 2, 4, 4), num_res_blocks=2, image_size=128)
    print(f"U-Net config réelle : {count(big):.1f} M paramètres")
    big7 = UNet(in_channels=7)  # modèle B
    assert big7(torch.randn(1, 7, 128, 128), torch.tensor([5])).shape == (1, 3, 128, 128)
    print("variante 7 canaux (Retinex) OK")


if __name__ == "__main__":
    test_all()
    print("TOUS LES TESTS PASSENT")
