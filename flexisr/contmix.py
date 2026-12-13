"""ContMix for the FlexiSR-Diff prior, adapted from OverLoCK (Apache-2.0).

Source: https://github.com/LMMMEng/OverLoCK/tree/main/models
Modifications: retain the deployed depthwise kernel, cache relative indices,
and use only the branches needed by ContMixNet. See THIRD_PARTY_NOTICES.md.
"""

from functools import lru_cache

import torch
import torch.nn.functional as F
from einops import einsum, rearrange
from torch import nn

try:
    from natten.functional import na2d_av
except (ImportError, OSError):
    na2d_av = None


class SEModule(nn.Module):
    def __init__(self, dim):
        super().__init__()
        hidden = max(16, dim // 8)
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.proj(x)


class LayerScale(nn.Module):
    def __init__(self, dim, init_value):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, 1, 1, 1) * init_value)
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        return F.conv2d(x, self.weight, self.bias, groups=x.shape[1])


class LayerNorm2d(nn.LayerNorm):
    def __init__(self, dim):
        super().__init__(normalized_shape=dim, eps=1e-6)

    def forward(self, x):
        x = super().forward(rearrange(x, 'b c h w -> b h w c'))
        return rearrange(x, 'b h w c -> b c h w').contiguous()


class GRN(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x):
        norm = torch.norm(x, p=2, dim=(-1, -2), keepdim=True)
        ratio = norm / (norm.mean(dim=1, keepdim=True) + 1e-6)
        return (self.gamma * ratio + 1) * x + self.beta


class LocalPosition(nn.Module):
    def __init__(self, dim, kernel_size):
        super().__init__()
        self.lk_origin = nn.Conv2d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)

    def forward(self, x):
        return self.lk_origin(x)


class ResDWConv(nn.Conv2d):
    def __init__(self, dim):
        super().__init__(dim, dim, kernel_size=3, padding=1, groups=dim)

    def forward(self, x):
        return x + super().forward(x)


def aggregate(attn, values, kernel):
    if na2d_av is not None:
        return na2d_av(attn, values, kernel_size=kernel)
    b, heads, h, w, _ = values.shape
    pad = kernel // 2
    values = rearrange(values, 'b g h w c -> b (g c) h w')
    windows = F.unfold(values, kernel_size=kernel).reshape(b, -1, h - 2 * pad, w - 2 * pad)
    rows = (torch.arange(h, device=values.device) - pad).clamp(0, h - kernel)
    cols = (torch.arange(w, device=values.device) - pad).clamp(0, w - kernel)
    windows = windows[:, :, rows[:, None], cols]
    windows = rearrange(windows, 'b (g c k) h w -> b g c h w k', g=heads, k=kernel**2)
    return einsum(attn, windows, 'b g h w k, b g c h w k -> b g h w c')


class ContMixBlock(nn.Module):
    def __init__(
        self, dim=64, kernel_size=7, smk_size=3, num_heads=1, mlp_ratio=2, ls_init_value=0.1
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.smk_size = smk_size
        self.num_heads = num_heads * 2
        self.scale = (dim // self.num_heads) ** -0.5
        hidden = int(dim * mlp_ratio)
        self.dwconv1 = ResDWConv(dim)
        self.norm1 = LayerNorm2d(dim)
        self.weight_query = nn.Sequential(
            nn.Conv2d(dim, dim // 2, 1, bias=False),
            nn.BatchNorm2d(dim // 2),
        )
        self.weight_key = nn.Sequential(
            nn.AdaptiveAvgPool2d(7),
            nn.Conv2d(dim, dim // 2, 1, bias=False),
            nn.BatchNorm2d(dim // 2),
        )
        self.weight_value = nn.Sequential(nn.Conv2d(dim, dim, 1, bias=False), nn.BatchNorm2d(dim))
        self.weight_proj = nn.Conv2d(49, kernel_size**2 + smk_size**2, 1)
        self.fusion_proj = nn.Sequential(nn.Conv2d(dim, dim, 1, bias=False), nn.BatchNorm2d(dim))
        self.lepe = nn.Sequential(LocalPosition(dim, kernel_size), nn.BatchNorm2d(dim))
        self.se_layer = SEModule(dim)
        self.gate = nn.Sequential(nn.Conv2d(dim, dim, 1, bias=False), nn.BatchNorm2d(dim), nn.SiLU())
        self.proj = nn.Sequential(nn.BatchNorm2d(dim), nn.Conv2d(dim, dim, 1))
        self.dwconv2 = ResDWConv(dim)
        self.norm2 = LayerNorm2d(dim)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, hidden, 1),
            nn.GELU(),
            ResDWConv(hidden),
            GRN(hidden),
            nn.Conv2d(hidden, dim, 1),
        )
        self.ls1 = LayerScale(dim, ls_init_value)
        self.ls2 = LayerScale(dim, ls_init_value)
        self.rpb1 = nn.Parameter(torch.empty(self.num_heads, 2 * smk_size - 1, 2 * smk_size - 1))
        self.rpb2 = nn.Parameter(
            torch.empty(self.num_heads, 2 * kernel_size - 1, 2 * kernel_size - 1)
        )
        nn.init.trunc_normal_(self.rpb1, std=0.02)
        nn.init.trunc_normal_(self.rpb2, std=0.02)

    @staticmethod
    @lru_cache(maxsize=16)
    def relative_index(height, width, kernel_size, device):
        k = kernel_size
        span = 2 * k - 1
        offsets = torch.arange(k)
        window = (offsets[:, None] * span + offsets).flatten()

        def centers(length):
            repeats = torch.ones(k, dtype=torch.long)
            repeats[k // 2] = length - k + 1
            return offsets.repeat_interleave(repeats)

        start = centers(height)[:, None] * span + centers(width)
        return (start.reshape(-1, 1) + window).flip(0).to(device)

    def apply_rpb(self, attn, bias, kernel):
        _, heads, h, w, _ = attn.shape
        index = self.relative_index(h, w, kernel, attn.device)
        values = bias.flatten(1)[:, index].reshape(1, heads, h, w, kernel**2)
        return (attn + values).softmax(-1)

    def forward(self, x):
        identity = self.dwconv1(x)
        x = self.norm1(identity)
        gate, lepe = self.gate(x), self.lepe(x)
        original = x.shape[-2:]
        h, w = original
        if min(h, w) < self.kernel_size:
            k = self.kernel_size
            h, w = (k, int(k / h * w)) if h < w else (int(k / w * h), k)
            x = F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)

        query = self.weight_query(x) * self.scale
        key = self.weight_key(x)
        value = self.weight_value(x)
        query = rearrange(query, 'b (g c) h w -> b g c (h w)', g=self.num_heads)
        key = rearrange(key, 'b (g c) h w -> b g c (h w)', g=self.num_heads)
        weight = einsum(query, key, 'b g c n, b g c l -> b g n l')
        weight = self.weight_proj(rearrange(weight, 'b g n l -> b l g n').contiguous())
        weight = rearrange(weight, 'b l g (h w) -> b g h w l', h=h, w=w)
        small, large = weight.split([self.smk_size**2, self.kernel_size**2], dim=-1)
        small = self.apply_rpb(small, self.rpb1, self.smk_size)
        large = self.apply_rpb(large, self.rpb2, self.kernel_size)
        value = rearrange(value, 'b (m g c) h w -> m b g h w c', m=2, g=self.num_heads)
        x1 = aggregate(small, value[0], self.smk_size)
        x2 = aggregate(large, value[1], self.kernel_size)
        x = rearrange(torch.cat((x1, x2), dim=1), 'b g h w c -> b (g c) h w')
        if (h, w) != original:
            x = F.adaptive_avg_pool2d(x, original)
        x = self.proj(gate * self.se_layer(self.fusion_proj(x) + lepe))
        x = self.dwconv2(identity + self.ls1(x))
        return x + self.ls2(self.mlp(self.norm2(x)))
