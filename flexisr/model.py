import math
from itertools import pairwise

import torch
from torch import nn

from .contmix import ContMixBlock, LayerNorm2d
from .data import SCALES, mean_source
from .detail import Condition, SkipAttention, WaveletDetail
from .ops import timestep_embedding

VARIANTS = ('baseline', 'adaptive', 'attention', 'wavelet', 'attention_wavelet')


def alpha_schedule(device=None):
    return (1 - torch.linspace(0.001, 0.2, 100, device=device)).cumprod(0)


def scale_batch(scale, lr):
    if isinstance(scale, int) and scale in SCALES:
        return torch.full((len(lr),), scale, device=lr.device, dtype=torch.long)
    if torch.is_tensor(scale) and scale.shape == (len(lr),):
        return scale.to(lr.device)
    raise ValueError('Provide scale 2, 4 or 8 for each adaptive LCR input')


class ContMixNet(nn.Module):
    def __init__(self, width=64, depth=3, v_pred=False):
        super().__init__()
        self.v_pred = v_pred
        if v_pred:
            self.stem_1x = nn.Sequential(nn.Conv2d(1, 24, 3, padding=1), nn.SiLU())
            self.stem_2x = nn.Sequential(nn.Conv2d(24, 48, 4, stride=2, padding=1), nn.SiLU())
            self.embed = nn.Conv2d(48, width, 4, stride=2, padding=1)
            self.register_buffer('alpha', alpha_schedule(), persistent=False)
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(16, 32, 4, stride=2, padding=1),
                nn.SiLU(),
            )
            self.embed = nn.Conv2d(32, width, 4, stride=2, padding=1)
        self.time = nn.Sequential(
            nn.Linear(64, width * 2), nn.SiLU(), nn.Linear(width * 2, 2 * width * depth)
        )
        self.blocks = nn.ModuleList(
            [
                ContMixBlock(
                    dim=width, num_heads=1, mlp_ratio=2, smk_size=3, kernel_size=7, ls_init_value=0.1
                )
                for _ in range(depth)
            ]
        )
        self.norms = nn.ModuleList([LayerNorm2d(width) for _ in range(depth)])
        if v_pred:
            self.decode = nn.Sequential(nn.Conv2d(width, 96, 3, padding=1), nn.PixelShuffle(2))
            self.up_1x = nn.Sequential(nn.Conv2d(72, 96, 3, padding=1), nn.SiLU(), nn.PixelShuffle(2))
            self.head = nn.Sequential(nn.Conv2d(48, 24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, 1, 3, padding=1))
        else:
            self.decode = nn.Sequential(nn.Conv2d(width, 128, 3, padding=1), nn.PixelShuffle(2))
            self.output = nn.Sequential(
                nn.Conv2d(64, 64, 3, padding=1),
                nn.SiLU(),
                nn.PixelShuffle(2),
                nn.Conv2d(16, 1, 3, padding=1),
            )
        self.register_buffer('times', timestep_embedding(torch.arange(100), 64))

    def forward(self, xt, t):
        if self.v_pred:
            shallow = self.stem_1x(xt)
            local = self.stem_2x(shallow)
        else:
            local = self.stem(xt)
        h = self.embed(local)
        params = self.time(self.times[t]).view(len(t), len(self.blocks), 2, -1, 1, 1)
        for i, (block, norm) in enumerate(zip(self.blocks, self.norms, strict=True)):
            scale, shift = params[:, i].unbind(1)
            h = block(norm(h) * (1 + scale) + shift)
        if self.v_pred:
            up = self.up_1x(torch.cat([local, self.decode(h)], dim=1))
            raw = self.head(torch.cat([shallow, up], dim=1))
            ab = self.alpha[t, None, None, None]
            return (ab.sqrt() * xt.float() + (1 - ab).sqrt() * raw.float()).float()
        return self.output(torch.cat([local, self.decode(h)], dim=1)).float()


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
    )


class LCR(nn.Module):
    def __init__(self, width=24, variant='baseline', deep_wavelet=False):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f'Unknown LCR variant: {variant}')
        self.width = width
        self.deep_wavelet = deep_wavelet
        self.variant = variant
        channels = [width * 2**i for i in range(5)]
        self.encoder = nn.ModuleList(
            [conv_block(4, width)]
            + [nn.Sequential(nn.MaxPool2d(2), conv_block(a, b)) for a, b in pairwise(channels)]
        )
        self.up = nn.ModuleList(
            [nn.ConvTranspose2d(c * 2, c, 2, stride=2) for c in reversed(channels[:-1])]
        )
        self.decoder = nn.ModuleList([conv_block(c * 2, c) for c in reversed(channels[:-1])])
        self.out = nn.Conv2d(width, 1, 1)
        nn.init.normal_(self.out.weight, std=0.005)
        nn.init.zeros_(self.out.bias)
        self.condition = self.gate = self.wavelet = self.attention = None
        if variant != 'baseline':
            self.condition = Condition(width)
            self.gate = nn.Conv2d(width, 1, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, math.log(0.15 / 0.85))
        if 'attention' in variant:
            self.attention = nn.ModuleList(SkipAttention(c) for c in channels[:2])
        if 'wavelet' in variant:
            self.wavelet = WaveletDetail(width * 2, bands=16) if deep_wavelet else WaveletDetail(width, bands=8)

    def forward(self, lr, prior, t=None, scale=None):
        x = torch.cat([lr, prior], dim=1)
        features = []
        for i, enc in enumerate(self.encoder):
            x = enc(x)
            if i == 0 and self.condition is not None:
                if t is None:
                    raise ValueError('An adaptive LCR requires a timestep')
                x = self.condition(x, t, scale_batch(scale, lr))
            features.append(x)
        if self.attention is not None:
            for i, attention in enumerate(self.attention):
                features[i] = attention(features[i])
        for up, dec, skip in zip(self.up, self.decoder, features[-2::-1], strict=True):
            x = dec(torch.cat([up(x), skip], dim=1))
        residual = self.out(x).float()
        if self.gate is None:
            return 0.85 * mean_source(lr) + 0.15 * prior + residual
        weight = self.gate(x).float().sigmoid()
        if self.wavelet is not None:
            detail = torch.cat([features[0], x], dim=1) if self.deep_wavelet else features[0]
            residual = residual + self.wavelet(detail).float()
        return torch.lerp(mean_source(lr), prior, weight) + residual


class Schedule:
    def __init__(self, device):
        self.alpha = alpha_schedule(device)

    def add_noise(self, clean, t, noise):
        ab = self.alpha[t, None, None, None]
        return ab.sqrt() * clean + (1 - ab).sqrt() * noise

    @torch.no_grad()
    def sample(self, denoiser, lcr, lr, steps=100, generator=None, scale=None, capture=None, eta=1.0):
        if not 0 <= eta <= 1:
            raise ValueError('eta must be in [0, 1]')
        if not 2 <= steps <= 100:
            raise ValueError('Use 2 to 100 reverse steps')
        if scale is not None:
            scale = scale_batch(scale, lr)

        def noise():
            return torch.randn(lr[:, :1].shape, generator=generator, device=lr.device)

        xt = noise()
        times = torch.linspace(99, 0, steps).round().long().tolist()
        for i, t in enumerate(times):
            ts = torch.full((len(lr),), t, device=lr.device, dtype=torch.long)
            prior = denoiser(xt, ts).clamp(-1, 1) * 0.5 + 0.5
            if capture is not None:
                capture(t, ts, prior)
            corrected = lcr(lr, prior, ts, scale).clamp(0, 1)
            if t == 0:
                return corrected
            ab, prev = self.alpha[t], self.alpha[times[i + 1]]
            a = ab / prev
            if eta < 1:
                x0_hat = 2 * corrected - 1
                eps_hat = (xt - ab.sqrt() * x0_hat) / (1 - ab).sqrt().clamp_min(1e-6)
                sigma = eta * ((1 - prev) / (1 - ab) * (1 - a)).clamp_min(0).sqrt()
                dir_xt = (1 - prev - sigma.square()).clamp_min(0).sqrt() * eps_hat
                xt = prev.sqrt() * x0_hat + dir_xt + (sigma * noise() if eta > 0 else 0.0)
                continue
            mu = (a.sqrt() * (1 - prev) * xt + prev.sqrt() * (1 - a) * (2 * corrected - 1)) / (1 - ab)
            xt = mu + ((1 - prev) * (1 - a) / (1 - ab)).sqrt() * noise()
