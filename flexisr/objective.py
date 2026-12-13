import math

import torch
import torch.nn.functional as F
from torch import nn

from .data import active, mean_source
from .detail import haar
from .metrics import ssim


def feature_prefilter(y):
    padded = F.pad(y, (1, 1, 1, 1), mode='reflect')
    return F.avg_pool2d(F.avg_pool2d(padded, 2, stride=1), 2, stride=1)


class FeatureDistance(nn.Module):
    def __init__(self, blocks=None, taps=(3, 8, 15), sharp=False):
        super().__init__()
        if blocks is None:
            from torchvision.models import VGG16_Weights, vgg16

            with torch.random.fork_rng(devices=[]):
                blocks = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16]
        self.blocks = blocks.eval().requires_grad_(False)
        self.taps = (1, 3, 8, 15) if sharp else taps
        self.sharp = sharp
        self.register_buffer('mu', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('sigma', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred, target):
        a = (pred.clamp(0, 1) - self.mu) / self.sigma
        refs = target.detach()
        weights = None
        if refs.size(1) == 3:
            mask = active(refs).flatten(1)
            weights = mask / mask.sum(1, keepdim=True)
            refs = refs.flatten(0, 1)[:, None]
        elif refs.size(1) != 1:
            raise ValueError('Provide a luminance target or three source slots')
        b = (refs - self.mu) / self.sigma
        losses = []
        for i, layer in enumerate(self.blocks):
            a, b = layer(a), layer(b)
            if i in self.taps:
                x, y = F.normalize(a.float(), dim=1), F.normalize(b.float(), dim=1)
                if weights is None:
                    losses.append((x - y).square().sum(1).mean((1, 2)))
                else:
                    sources = y.unflatten(0, (len(a), 3))
                    norm = y.square().sum(1).mean((1, 2)).view_as(weights)
                    center = (sources * weights[:, :, None, None, None]).sum(1)
                    dot = (x * (x - 2 * center)).sum(1).mean((1, 2))
                    losses.append(dot + (norm * weights).sum(1))
        if self.sharp:
            return sum(w * loss for w, loss in zip((0.30, 0.30, 0.25, 0.15), losses, strict=True))
        return 0.2 * losses[0] + 0.35 * losses[1] + 0.45 * losses[2]


def source_weights(hr, detail_bias):
    if not 0 <= detail_bias <= 1:
        raise ValueError('Detail bias must be in [0, 1]')
    mask = active(hr).flatten(1)
    uniform = mask / mask.sum(1, keepdim=True)
    if not detail_bias:
        return uniform
    smooth = F.avg_pool2d(hr, 5, stride=1, padding=2, count_include_pad=False)
    texture = ((hr - smooth).abs().mean((2, 3)) + 1e-5) * mask
    return torch.lerp(uniform, texture / texture.sum(1, keepdim=True), detail_bias)


def source_similarity(pred, hr, detail_bias=0.0):
    weights = source_weights(hr, detail_bias)
    scores = ssim(pred.expand_as(hr).reshape(-1, 1, *hr.shape[-2:]), hr.flatten(0, 1)[:, None])
    return (scores.view_as(weights) * weights).sum(1)


def contrast_error(pred, target):
    images = torch.cat((pred, target))
    losses = []
    for _ in range(2):
        detail = images - F.avg_pool2d(images, 5, stride=1, padding=2, count_include_pad=False)
        energy = torch.sqrt(F.avg_pool2d(detail.square(), 8, stride=4) + 1e-5)
        a, b = energy.chunk(2)
        losses.append((a - b).abs().mean((1, 2, 3)))
        images = F.avg_pool2d(images, 2)
    return 0.5 * (losses[0] + losses[1])


def grid_error(pred, target):
    error = pred - target
    high = error - F.avg_pool2d(error, 5, stride=1, padding=2, count_include_pad=False)
    phases = F.avg_pool2d(F.pixel_unshuffle(high, 4), 6, stride=4)
    deviation = phases - phases.mean(1, keepdim=True)
    return (torch.sqrt(deviation.square().mean(1) + 1e-8) - 1e-4).mean((1, 2))


def ms_ssim(pred, ref):
    factors = []
    for i, weight in enumerate((0.20, 0.35, 0.45)):
        x, y, xx, yy, xy = F.avg_pool2d(
            torch.cat([pred, ref, pred.square(), ref.square(), pred * ref]), 7, stride=1
        ).chunk(5)
        variance = (xx - x.square()).clamp_min(0) + (yy - y.square()).clamp_min(0)
        cs = (2 * (xy - x * y) + 0.03**2) / (variance + 0.03**2)
        if i == 2:
            cs = cs * (2 * x * y + 0.01**2) / (x.square() + y.square() + 0.01**2)
        else:
            pred = F.avg_pool2d(pred, 2)
            ref = F.avg_pool2d(ref, 2)
        factors.append(cs.mean((1, 2, 3)).clamp(1e-6, 1).pow(weight))
    return factors[0] * factors[1] * factors[2]


def fft_error(pred, target):
    with torch.autocast(pred.device.type, enabled=False):
        fp = torch.fft.rfft2(pred.float(), norm='ortho')
        ft = torch.fft.rfft2(target.float(), norm='ortho')
        h, w = pred.shape[-2:]
        y = torch.fft.fftfreq(h, device=pred.device)[:, None]
        x = torch.fft.rfftfreq(w, device=pred.device)
        radius = (x.square() + y.square()).sqrt()
        weight = 1 + 2 * radius / radius.max().clamp_min(1e-6)
        delta = ((fp.real - ft.real).square() + (fp.imag - ft.imag).square() + 1e-12).sqrt()
        focus = (delta.detach() / delta.detach().amax((-1, -2), keepdim=True).clamp_min(1e-5)).sqrt()
        magnitude = (fp.abs().log1p() - ft.abs().log1p()).abs()
        return (weight * (focus * delta + magnitude)).mean((1, 2, 3))


class FusionLoss(nn.Module):
    def __init__(
        self,
        objective,
        data,
        *,
        source_weight=0.05,
        feature_weight=0.025,
        grid_weight=0.0,
        fft_weight=0.0,
        smooth_features=False,
        source_features=False,
        detail_bias=0.0,
    ):
        super().__init__()
        if objective not in ('multi', 'balanced', 'aligned', 'perceptual', 'sharp'):
            raise ValueError(f'Unknown composite objective: {objective}')
        if not all(math.isfinite(v) and v >= 0 for v in (source_weight, feature_weight, grid_weight, fft_weight)):
            raise ValueError('Loss weights must be finite and nonnegative')
        self.objective = objective
        self.source_weight = source_weight
        self.detail_bias = detail_bias
        self.feature_weight = feature_weight
        self.grid_weight = grid_weight
        self.fft_weight = fft_weight
        self.smooth_features = smooth_features and objective != 'sharp'
        self.source_features = source_features
        self.features = None
        if objective in ('perceptual', 'sharp') and feature_weight:
            self.features = FeatureDistance(sharp=objective == 'sharp').to(data.device, memory_format=torch.channels_last)
        self.register_buffer(
            'weights', data.new_tensor([0.35, 0.05, 0.15, 0.20, 0.25] if objective == 'sharp' else [0.4, 0.25, 0.15, 0.1, 0.1], dtype=torch.float)
        )
        with torch.no_grad():
            sel = torch.linspace(0, len(data) - 1, min(192, len(data)), device=data.device).long()
            samples = []
            for indices in sel.split(16):
                batch = data[indices].float()
                samples.append(
                    self.components(mean_source(batch[:, :3]), batch[:, 3:4], batch[:, 4:])
                )
            scale = torch.cat(samples).mean(0).clamp_min(1e-5)
            self.register_buffer('normalizers', scale)

    def references(self, em, hr):
        if self.objective not in ('multi', 'sharp'):
            base = mean_source(hr)
            target = 0.35 * em + 0.65 * base
        else:
            target = base = em
        return target, base

    def components(self, pred, em, hr):
        return self._loss_terms(pred, *self.references(em, hr))

    def _loss_terms(self, pred, target, base):
        dims = (1, 2, 3)
        delta = pred - target
        charbonnier = torch.sqrt(delta.square() + 1e-6).mean(dims)
        mse = (pred - base).square().mean(dims)
        structure = 1 - ms_ssim(pred, target)
        if self.objective == 'sharp':
            edge = 0
            for dim in (-1, -2):
                dy = target.diff(dim=dim)
                err = (pred.diff(dim=dim) - dy).abs()
                edge = edge + 0.5 * (err * (1 + (3 * dy.abs()).clamp_max(1.5))).mean(dims)
            low, wave = delta, 0
            for weight in (0.50, 0.30, 0.20):
                low, bands = haar(low)
                wave = wave + weight * bands.abs().mean(dims)
            return torch.stack([charbonnier, mse, structure, edge, wave], dim=1)
        edge = 0.5 * sum(torch.diff(delta, dim=d).abs().mean(dims) for d in (-1, -2))
        low, bands = haar(delta)
        coarse = haar(low)[1]
        wave = 0.75 * bands.abs().mean(dims) + 0.25 * coarse.abs().mean(dims)
        return torch.stack([charbonnier, mse, structure, edge, wave], dim=1)

    def forward(self, pred, em, hr):
        with torch.autocast(pred.device.type, enabled=False):
            pred, em, hr = pred.float(), em.float(), hr.float()
            target, base = self.references(em, hr)
            components = self._loss_terms(pred, target, base)
            cost = 0.02 * (components * (self.weights / self.normalizers)).sum(1)
            if self.objective in ('aligned', 'perceptual', 'sharp'):
                cost = cost + self.source_weight * (1 - source_similarity(pred, hr, self.detail_bias))
                cost = cost + (0.12 if self.objective == 'sharp' else 0.08) * contrast_error(pred, target)
            if self.objective == 'sharp' and self.fft_weight:
                cost = cost + self.fft_weight * fft_error(pred, target)
            if self.grid_weight:
                cost = cost + self.grid_weight * grid_error(pred, target)
            if self.features is not None:
                target = hr if self.source_features else target
                if self.smooth_features:
                    pred, target = feature_prefilter(pred), feature_prefilter(target)
        if self.features is not None:
            cost = cost + self.feature_weight * self.features(pred, target)
        return cost
