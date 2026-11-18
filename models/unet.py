"""U-Net de prédiction du bruit pour le DDPM conditionnel (NightVision Gen).

L'entrée est la concaténation [x_t, image_sombre (, carte_illumination)] sur l'axe
des canaux. Pour le modèle A : in_channels = 3 + 3 = 6.
Pour le modèle B (Retinex) : in_channels = 3 + 3 + 1 = 7.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPosEmb(nn.Module):
    """Embedding sinusoïdal du pas de diffusion t (comme le positional encoding du Transformer)."""

    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / (half - 1)
        )
        args = t.float()[:, None] * freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, t_dim, groups=8, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.t_proj = nn.Linear(t_dim, out_ch)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.t_proj(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    """Auto-attention spatiale à une tête (utilisée seulement aux basses résolutions)."""

    def __init__(self, ch, groups=8):
        super().__init__()
        self.norm = nn.GroupNorm(groups, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, c, h * w).unbind(1)
        q, k, v = (z.transpose(1, 2).unsqueeze(1) for z in (q, k, v))  # (b,1,hw,c)
        out = F.scaled_dot_product_attention(q, k, v)  # (b,1,hw,c)
        out = out.squeeze(1).transpose(1, 2).reshape(b, c, h, w)
        return x + self.proj(out)


class Block(nn.Module):
    """ResBlock suivi (optionnellement) d'une attention."""

    def __init__(self, in_ch, out_ch, t_dim, attn=False, dropout=0.0):
        super().__init__()
        self.res = ResBlock(in_ch, out_ch, t_dim, dropout=dropout)
        self.attn = SelfAttention(out_ch) if attn else nn.Identity()

    def forward(self, x, t_emb):
        return self.attn(self.res(x, t_emb))


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 6,       # x_t (3) + image sombre (3) [+ illumination (1) pour B]
        out_channels: int = 3,      # bruit prédit
        base_ch: int = 64,
        ch_mults=(1, 2, 4, 4),      # 128 -> 64 -> 32 -> 16
        num_res_blocks: int = 2,
        attn_resolutions=(16,),
        image_size: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__()
        t_dim = base_ch * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(base_ch),
            nn.Linear(base_ch, t_dim),
            nn.SiLU(),
            nn.Linear(t_dim, t_dim),
        )
        self.in_conv = nn.Conv2d(in_channels, base_ch, 3, padding=1)

        # ---- Encodeur ----
        self.down = nn.ModuleList()
        skip_chs = [base_ch]
        ch, res = base_ch, image_size
        for i, m in enumerate(ch_mults):
            out = base_ch * m
            for _ in range(num_res_blocks):
                self.down.append(Block(ch, out, t_dim, attn=res in attn_resolutions, dropout=dropout))
                ch = out
                skip_chs.append(ch)
            if i < len(ch_mults) - 1:
                self.down.append(Downsample(ch))
                skip_chs.append(ch)
                res //= 2

        # ---- Goulot ----
        self.mid1 = Block(ch, ch, t_dim, attn=True, dropout=dropout)
        self.mid2 = Block(ch, ch, t_dim, attn=False, dropout=dropout)

        # ---- Décodeur (avec skip connections) ----
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(ch_mults))):
            out = base_ch * m
            res = image_size // (2 ** i)
            for _ in range(num_res_blocks + 1):
                self.up.append(
                    Block(ch + skip_chs.pop(), out, t_dim, attn=res in attn_resolutions, dropout=dropout)
                )
                ch = out
            if i > 0:
                self.up.append(Upsample(ch))

        self.out_norm = nn.GroupNorm(8, ch)
        self.out_conv = nn.Conv2d(ch, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(t)
        h = self.in_conv(x)
        skips = [h]
        for layer in self.down:
            h = layer(h, t_emb) if isinstance(layer, Block) else layer(h)
            skips.append(h)

        h = self.mid1(h, t_emb)
        h = self.mid2(h, t_emb)

        for layer in self.up:
            if isinstance(layer, Block):
                h = layer(torch.cat([h, skips.pop()], dim=1), t_emb)
            else:
                h = layer(h)
        return self.out_conv(F.silu(self.out_norm(h)))
