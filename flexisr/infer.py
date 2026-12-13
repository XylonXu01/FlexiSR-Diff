"""Apply a saved pair of FlexiSR-Diff networks to registered LR inputs."""

import argparse
import json
import os
from pathlib import Path

if __name__ == '__main__':
    os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .data import SCALES, prepare, read_image
from .model import LCR, ContMixNet, Schedule

CHROMA_MODES = ('legacy', 'adaptive')


class Fusion:
    def __init__(self, run, device, *, last_lcr=False):
        self.schedule = Schedule(device)
        self.epochs = {}
        suffix = 'final' if (run / 'prior_final.pt').is_file() else 'best'
        for name in ['prior', 'lcr']:
            use_last = name == 'lcr' and last_lcr
            tag = 'last' if use_last else suffix
            state = torch.load(run / f'{name}_{tag}.pt', map_location='cpu', weights_only=True)
            weights = state['model']
            if name == 'prior':
                self.prior = ContMixNet(state.get('width', 64), state.get('depth', 3),
                                        state.get('v_pred', False))
            else:
                self.lcr = LCR(state.get('width', 24), state.get('variant', 'baseline'),
                               state.get('deep_wavelet', False))
                self.eta = state.get('eta', 1.0)
                self.chroma = state.get('chroma', 'legacy')
                if use_last and state.get('ema') is not None:
                    weights = state['ema']['model']
                config = run / 'lcr_config.json'
                if use_last and 'chroma' not in state and config.exists():
                    self.chroma = json.loads(config.read_text()).get('chroma', 'legacy')
            model = getattr(self, name)
            self.epochs[name] = state['epoch']
            model.load_state_dict(weights, strict=True)
            model.to(device, memory_format=torch.channels_last).eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, lr, steps, seed, scale=None, eta=None):
        gen = torch.Generator(device=lr.device).manual_seed(seed)
        h, w = lr.shape[-2:]
        if h % 16 or w % 16:
            lr = F.pad(lr, (0, -w % 16, 0, -h % 16), mode='replicate')
        with torch.autocast('cuda', enabled=lr.is_cuda, dtype=torch.bfloat16):
            out = self.schedule.sample(self.prior, self.lcr, lr, steps, gen, scale, eta=self.eta if eta is None else eta)
        if not torch.isfinite(out).all():
            raise FloatingPointError('Non-finite output')
        return out[:, :, :h, :w]


def adaptive_chroma(vi, raw):
    def blur(x, sigma):
        return cv2.GaussianBlur(x, (0, 0), sigma)

    mid, coarse = blur(raw, 1.6), blur(raw, 2.6)
    band = mid - coarse
    energy = blur(np.sum(band**2, axis=2), 1.2)
    gain = 2.5 * energy / (energy + 16)
    level = blur(np.max(vi, axis=2).astype(np.float32), 1.5)
    border = np.median(np.vstack((level[:8], level[-8:])))
    floor = min(border, np.percentile(level[::4, ::4], 25), 25)
    support = np.clip((level - floor - 1) / 12, 0, 1)
    return (coarse + band * gain[..., None]) * support[..., None]


def match_luminance(bgr, y):
    weights = np.array([0.114, 0.587, 0.299], dtype=np.float32)
    for _ in range(3):
        error = y.astype(np.int16) - cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mask = error != 0
        if not mask.any():
            break
        delta = error[mask, None]
        values = bgr[mask].astype(np.float32)
        available = np.where(delta > 0, values < 255, values > 0)
        gain = (available * weights).sum(axis=1, keepdims=True)
        shift = np.round(delta / gain.clip(min=0.114))
        bgr[mask] = np.clip(values + shift, 0, 255).astype(np.uint8)
    return bgr


def colorize(y, vi, colored, provided, mode='legacy'):
    if mode not in CHROMA_MODES:
        raise ValueError(f'Unknown chroma mode: {mode}')
    if not colored:
        return cv2.cvtColor(y, cv2.COLOR_GRAY2BGR)
    ycc = cv2.cvtColor(vi, cv2.COLOR_BGR2YCrCb)
    if provided:
        raw = ycc[:, :, 1:].astype(np.float32)
        chroma = (
            adaptive_chroma(vi, raw - 128)
            if mode == 'adaptive'
            else cv2.GaussianBlur(raw, (7, 7), 1.4) - 128
        )
        result = 128 + chroma * np.minimum(y[..., None] / 25.0, 1)
        ycc[:, :, 1:] = result.round().clip(0, 255).astype(np.uint8)
    ycc[:, :, 0] = y
    bgr = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
    return match_luminance(bgr, y) if provided and mode == 'adaptive' else bgr


def save_image(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise OSError(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        'inputs', nargs='+', type=Path, help='Two or three aligned images in mod1 mod2 [mod3] order'
    )
    p.add_argument(
        '--run',
        type=Path,
        default=Path('weights'),
        help='Directory containing paired weights (default: weights)',
    )
    p.add_argument('--out', type=Path, default=Path('runs/output.png'))
    p.add_argument('--scale', type=int, choices=SCALES, required=True)
    p.add_argument('--provided', action='store_true', help='Dataset precomputed 256px inputs')
    p.add_argument('--color', action='store_true', help='Use the second input as PET/SPECT chroma')
    p.add_argument(
        '--chroma', choices=CHROMA_MODES, help='Override the display recipe in the LCR checkpoint'
    )
    p.add_argument(
        '--last-lcr', action='store_true', help='Use the last training checkpoint, preferring EMA'
    )
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--seed', type=int, default=3407)
    p.add_argument('--eta', type=float)
    args = p.parse_args()
    if len(args.inputs) not in (2, 3):
        p.error('Expected two or three aligned input images.')
    if not 2 <= args.steps <= 100:
        p.error('--steps must be between 2 and 100.')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu' and 'OMP_NUM_THREADS' not in os.environ:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    y, imgs = prepare([read_image(path) for path in args.inputs], args.scale, args.provided)
    engine = Fusion(args.run, device, last_lcr=args.last_lcr)
    out = engine(
        torch.tensor(y, device=device)[None].float() / 255, args.steps, args.seed, args.scale, args.eta
    )
    pred = out[0, 0].mul(255).round().byte().cpu().numpy()
    save_image(
        args.out, colorize(pred, imgs[1], args.color, args.provided, args.chroma or engine.chroma)
    )
    print(f'{engine.epochs} saved {args.out}, shape={pred.shape}')


if __name__ == '__main__':
    main()
