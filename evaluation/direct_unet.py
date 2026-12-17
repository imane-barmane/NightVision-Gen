"""Baseline Direct U-Net v2 : régression directe Low -> High (résiduelle), sans diffusion.
NOUVELLE baseline (le code du Direct U-Net historique n'a pas été retrouvé)."""
import torch, torch.nn as nn

def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())

class DirectUNet(nn.Module):
    def __init__(self, c=(32, 64, 128)):
        super().__init__()
        self.e1, self.e2, self.mid = _block(3, c[0]), _block(c[0], c[1]), _block(c[1], c[2])
        self.d1, self.d2 = nn.Conv2d(c[0], c[0], 3, 2, 1), nn.Conv2d(c[1], c[1], 3, 2, 1)
        self.u2, self.u1 = nn.ConvTranspose2d(c[2], c[1], 2, 2), nn.ConvTranspose2d(c[1], c[0], 2, 2)
        self.dec2, self.dec1 = _block(2 * c[1], c[1]), _block(2 * c[0], c[0])
        self.out = nn.Conv2d(c[0], 3, 3, padding=1)

    def forward(self, x):                      # x : [0,1], H et W divisibles par 4
        s1 = self.e1(x); s2 = self.e2(self.d1(s1)); m = self.mid(self.d2(s2))
        h = self.dec2(torch.cat([self.u2(m), s2], 1))
        h = self.dec1(torch.cat([self.u1(h), s1], 1))
        return x + self.out(h)                 # prédiction résiduelle
