"""Paired Harvard data. Image tensors use [0,1], absent third modalities use zero."""

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .ops import smooth_residual

DEFAULT_ROOT = Path('Dataset')
MODES = ('mod1', 'mod2', 'mod3')
SCALES = (2, 4, 8)

# These are file series, not independently verified patient IDs.
VAL = {2: {16, 10}, 3: {7, 20, 38}}
TEST = {2: {30, 37, 33, 9, 18}, 3: {3, 6, 11, 15, 16, 24, 27, 32, 40, 43}}


def split_for(n, name, pet_holdout=None):
    stem = Path(name).stem
    group = int(stem.split('-')[-1][:-3] if n == 2 else stem.split('-')[0])
    if group in VAL[n] or (n == 2 and group == pet_holdout):
        return 'val'
    return 'test' if group in TEST[n] else 'train'


def records(root, split, pet_holdout=None):
    if split not in ('train', 'val', 'test', 'all'):
        raise ValueError(split)
    if pet_holdout not in (None, 25, 41):
        raise ValueError('Use a PET-MRI series from the original training partition')
    rows = []
    for n in (2, 3):
        folder = root / 'HR' / f'{n}-Modal'
        names = {p.name for p in (folder / MODES[0]).glob('*.png')}
        if not names:
            raise FileNotFoundError(folder / MODES[0])
        for mod in MODES[1:n]:
            diff = names ^ {p.name for p in (folder / mod).glob('*.png')}
            if diff:
                raise ValueError(f'Unpaired files in {folder}/{mod}: {sorted(diff)[:5]}')
        rows.extend(
            (n, name)
            for name in sorted(names)
            if split == 'all' or split_for(n, name, pet_holdout) == split
        )
    return rows


def read_image(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f'Cannot decode {path}')
    return img


def bicubic(img, scale):
    h, w = img.shape[:2]
    lr = Image.fromarray(img).resize((w // scale, h // scale), Image.Resampling.BICUBIC)
    return np.asarray(lr.resize((w, h), Image.Resampling.BICUBIC))


def correct_background(img, scale):
    border = np.concatenate([img[:8], img[-8:]], axis=0)
    bias = np.median(border, axis=(0, 1))
    bias = np.minimum(bias, np.percentile(img[::4, ::4], 25, axis=(0, 1)))
    attenuation = {2: 0.0044, 4: 0.003, 8: 0.0026}[scale]
    gain = max(0.5, 1 - attenuation * bias.mean())
    return np.clip((img.astype(np.float32) - bias) / gain, 0, 255).round().astype(np.uint8)


def prepare(imgs, scale, provided):
    if len(imgs) not in (2, 3) or any(im.shape != imgs[0].shape for im in imgs):
        raise ValueError('Expected two or three aligned images with matching dimensions')
    if provided:
        imgs = [correct_background(im, scale) for im in imgs]
    elif scale != 1:
        h, w = imgs[0].shape[:2]
        imgs = [
            np.asarray(Image.fromarray(im).resize((w * scale, h * scale), Image.Resampling.BICUBIC))
            for im in imgs
        ]
    y = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in imgs]
    if len(imgs) == 2:
        y.append(np.zeros_like(y[0]))
    return np.stack(y), imgs


def read_group(root, row, kind, scale=1, color=False):
    n, name = row
    if kind not in ('hr', 'provided', 'bicubic'):
        raise ValueError(kind)
    folder = root / f'{n}-Modal' / f'x{scale}' if kind == 'provided' else root / 'HR' / f'{n}-Modal'
    imgs = [read_image(folder / mod / name) for mod in MODES[:n]]
    if kind == 'bicubic':
        imgs = [bicubic(im, scale) for im in imgs]
    y, imgs = prepare(imgs, scale if kind == 'provided' else 1, kind == 'provided')
    return (y, imgs) if color else y


def active(x):
    third = (x[:, 2:3].amax((-1, -2), keepdim=True) > 0).float()
    return torch.cat([torch.ones_like(third).expand(-1, 2, -1, -1), third], dim=1)


def mean_source(x):
    return x.sum(1, keepdim=True) / active(x).sum(1, keepdim=True)


@torch.no_grad()
def em_target(hr):
    mask = active(hr)
    count = mask.sum(1, keepdim=True)
    base = hr.sum(1, keepdim=True) / count
    obs = (hr.sum(1, keepdim=True) - hr) / (count - 1)
    detail = hr - F.avg_pool2d(hr, 5, stride=1, padding=2, count_include_pad=False)
    strongest = detail.gather(1, detail.abs().argmax(1, keepdim=True))
    estimate = (base + 0.8 * (strongest - detail.sum(1, keepdim=True) / count)).clamp(0, 1)
    precision = mask * torch.rsqrt((obs - estimate).square() + 1e-4)
    smooth = smooth_residual(estimate - base)
    rho = 0.5
    residual = (precision * (obs - base)).sum(1, keepdim=True) + rho * smooth
    return (base + residual / (precision.sum(1, keepdim=True) + rho)).clamp(0, 1)


def binomial_blur(x):
    k1 = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=x.device, dtype=x.dtype) / 16.0
    k2d = (k1[:, None] * k1[None, :]).view(1, 1, 5, 5).expand(x.size(1), 1, 5, 5)
    return F.conv2d(F.pad(x, (2, 2, 2, 2), mode='reflect'), k2d, groups=x.size(1))


@torch.no_grad()
def sharp_em_target(hr):
    mask = active(hr)
    g0 = hr
    g1 = binomial_blur(g0)
    g2 = binomial_blur(g1)
    g3 = binomial_blur(g2)
    g4 = binomial_blur(g3)
    fused_detail = torch.zeros_like(hr[:, :1])
    for band in (g0 - g1, g1 - g2, g2 - g3, g3 - g4):
        energy = binomial_blur(band.square() + 1e-8)
        w = mask * (energy + 1e-8).pow(2.0)
        w = w / w.sum(1, keepdim=True).clamp_min(1e-8)
        fused_detail = fused_detail + (w * band).sum(1, keepdim=True)
    em_low = em_target(hr)
    for _ in range(4):
        em_low = binomial_blur(em_low)
    sal_w = mask * (g4 + 0.15).pow(1.5)
    sal_low = (g4 * sal_w).sum(1, keepdim=True) / sal_w.sum(1, keepdim=True)
    return (0.5 * em_low + 0.5 * sal_low + fused_detail).clamp(0, 1)
