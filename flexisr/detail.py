import torch
import torch.nn.functional as F
from torch import nn

from .ops import timestep_embedding


class Condition(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.scale = nn.Embedding(3, 16)
        self.register_buffer('times', timestep_embedding(torch.arange(100), 32))
        self.affine = nn.Sequential(nn.Linear(48, 64), nn.SiLU(), nn.Linear(64, width * 2))
        nn.init.normal_(self.affine[-1].weight, std=0.015)
        nn.init.zeros_(self.affine[-1].bias)

    def forward(self, x, t, scales):
        ids = torch.log2(scales.float()).long() - 1
        code = torch.cat((self.times[t], self.scale(ids)), dim=-1)
        gain, offset = self.affine(code).chunk(2, dim=1)
        return x * (1 + gain[:, :, None, None]) + offset[:, :, None, None]


class SkipAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        hidden = max(4, width // 8)
        self.channel = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, width))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        nn.init.zeros_(self.channel[-1].bias)
        nn.init.normal_(self.channel[-1].weight, std=0.02)
        nn.init.normal_(self.spatial.weight, std=0.01)

    def forward(self, x):
        c = self.channel(x.mean((2, 3))) + self.channel(x.amax((2, 3)))
        x = x * (2 * c.sigmoid())[:, :, None, None]
        s = self.spatial(torch.cat((x.mean(1, keepdim=True), x.amax(1, keepdim=True)), dim=1))
        return x * (2 * s.sigmoid())


def haar(x):
    a, b = x[..., ::2, ::2], x[..., ::2, 1::2]
    c, d = x[..., 1::2, ::2], x[..., 1::2, 1::2]
    top, bottom = a + b, c + d
    left, right = a - b, c - d
    return (top + bottom) * 0.5, torch.cat((top - bottom, left + right, left - right), 1) * 0.5


def inverse_haar(low, high):
    v, h, d = high.chunk(3, dim=1)
    a, b = low + v, low - v
    c, e = h + d, h - d
    samples = torch.stack((a + c, a - c, b + e, b - e), dim=2)
    return F.pixel_shuffle(samples.flatten(1, 2) * 0.5, 2)


class WaveletDetail(nn.Module):
    def __init__(self, width, bands=8):
        super().__init__()
        self.project = nn.Conv2d(width, bands, 1, bias=False)
        self.filter = nn.Sequential(
            nn.Conv2d(bands * 4, bands * 2, 3, padding=1), nn.SiLU(), nn.Conv2d(bands * 2, 6, 1)
        )
        nn.init.normal_(self.filter[-1].weight, std=0.002)
        nn.init.zeros_(self.filter[-1].bias)

    def forward(self, shallow):
        low, high = haar(self.project(shallow))
        detail, reliability = self.filter(torch.cat((low, high), dim=1)).chunk(2, 1)
        return inverse_haar(torch.zeros_like(detail[:, :1]), detail * reliability.sigmoid())
