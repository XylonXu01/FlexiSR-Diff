"""Train the two stages separately. Run with python -m flexisr.train prior|lcr."""

import argparse
import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == '__main__':
    os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .data import DEFAULT_ROOT, SCALES, active, em_target, mean_source, read_group, records
from .detail import haar
from .data import sharp_em_target
from .infer import CHROMA_MODES
from .metrics import ssim
from .model import LCR, VARIANTS, ContMixNet, Schedule
from .objective import FusionLoss
from .strategy import EMA, collect_replay, hard_examples, training_order


def save_checkpoint(path, state):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def lr_factor(epoch, epochs, schedule_epochs=None):
    duration = epochs if schedule_epochs is None else schedule_epochs
    if not 1 <= epoch <= epochs <= duration:
        raise ValueError('Expected 1 <= epoch <= epochs <= schedule_epochs')
    return 0.08 + 0.92 * (1 + math.cos(math.pi * (epoch - 1) / duration)) / 2


def training_splits(root, all_data, pet_holdout=None):
    if all_data:
        if pet_holdout is not None:
            raise ValueError('A held-out series is incompatible with full training')
        return {'train': records(root, 'all'), 'val': [], 'test': []}
    return {part: records(root, part, pet_holdout) for part in ('train', 'val', 'test')}


def initialize_refinement(source, run, net, suffix='best'):
    dest = run / f'prior_{suffix}.pt'
    if dest.exists():
        raise FileExistsError(f'Use a new refinement directory to preserve {dest}')
    state = torch.load(source / f'lcr_{suffix}.pt', map_location='cpu', weights_only=True)
    if (state.get('width', 24), state.get('variant', 'baseline'), state.get('deep_wavelet', False)) != (
        net.width, net.variant, net.deep_wavelet
    ):
        raise ValueError('Refinement architecture mismatch')
    net.load_state_dict(state['model'])
    print(f'Refining LCR from epoch {state["epoch"]} with frozen prior', flush=True)
    shutil.copyfile(source / dest.name, dest)


def scale_labels(groups, device):
    return torch.tensor(SCALES, device=device).repeat_interleave(groups).repeat(2)


def cache(root, rows, stage, device, include_hr=False, target_mode='em'):
    def read(kind, scale=1):
        with ThreadPoolExecutor(max_workers=8) as pool:
            arr = np.stack(list(pool.map(lambda r: read_group(root, r, kind, scale), rows)))
        return torch.from_numpy(arr).to(device).float().div_(255)

    hr = read('hr')
    target_fn = sharp_em_target if target_mode == 'sharp' else em_target
    target = torch.cat([target_fn(batch) for batch in hr.split(32)])
    if stage == 'prior':
        return torch.cat([hr, target], 1).half()
    variants = []
    for kind in ('bicubic', 'provided'):
        for scale in SCALES:
            items = [read(kind, scale), target]
            if include_hr:
                items.append(hr)
            variants.append(torch.cat(items, 1).half())
    return torch.cat(variants)


def patches(x, size, aug_mode='dihedral'):
    b, _, h, w = x.shape
    if size == h == w and aug_mode == 'none':
        return x.float()
    device = x.device
    offsets = torch.arange(size, device=device)
    y = torch.randint(h - size + 1, (b, 1, 1), device=device) + offsets[:, None]
    z = torch.randint(w - size + 1, (b, 1, 1), device=device) + offsets[None, :]
    p = x.permute(0, 2, 3, 1)[torch.arange(b, device=device)[:, None, None], y, z]
    p = p.permute(0, 3, 1, 2).float()
    if aug_mode == 'none':
        return p
    if aug_mode == 'hflip':
        return p.flip(3) if torch.rand(()) < 0.5 else p
    flips = torch.randint(2, (3,)).tolist()
    if flips[0]:
        p = p.flip(2)
    if flips[1]:
        p = p.flip(3)
    return p.transpose(2, 3) if flips[2] else p


def reconstruction_error(pred, target, detail):
    err2 = (pred - target).square()
    cost = 0.5 * (err2 + torch.sqrt(err2 + 1e-6)).mean((1, 2, 3))
    if detail:
        cost = cost + 0.06 * (1 - ssim(pred, target))
        for dim in (-1, -2):
            dy = torch.diff(target, dim=dim)
            delta = (torch.diff(pred, dim=dim) - dy).abs()
            cost = cost + 0.08 * (delta * (1 + (4 * dy.abs()).clamp_max(1))).mean((1, 2, 3))
    return cost


def lcr_loss(pred, target, detail=False):
    return reconstruction_error(pred, target, detail).mean()


def train_loss(stage, net, prior, s, batch, detail=False, scale=None, criterion=None, replay=None,
               low_t_prob=0.0, target_mode='em'):
    source, label = batch[:, :3], batch[:, 3:4]
    if replay is not None:
        return correction_loss(net, batch, scale, *replay, detail, criterion)
    t = torch.randint(100, (len(batch),), device=batch.device)
    if stage == 'lcr' and low_t_prob:
        u = torch.rand(len(batch), device=batch.device)
        t = torch.where(u < low_t_prob, torch.randint_like(t, 3, 16), t)
        t = torch.where(u < 0.6 * low_t_prob, torch.randint_like(t, 3), t)
    noise = torch.randn_like(label)
    if stage == 'prior':
        u = torch.rand(len(batch), 1, 1, 1, device=batch.device)
        if net.v_pred:
            strength = sum(source.diff(dim=d).abs().mean((2, 3)) for d in (-1, -2))
            idx = strength.argmax(1)[:, None, None, None]
            single = source.gather(1, idx.expand_as(label))
            x0 = torch.where(u < 0.85, label, single) * 2 - 1
            delta = net(s.add_noise(x0, t, noise), t) - x0
            dims = (1, 2, 3)
            grad = 0.5 * sum(delta.diff(dim=d).abs().mean(dims) for d in (-1, -2))
            cost = delta.abs().mean(dims) + 0.5 * grad + 0.5 * haar(delta)[1].abs().mean(dims)
            return (cost * (1 - s.alpha[t]).rsqrt().clamp_max(8)).mean()
        idx = (u * 2 * active(source).sum(1, keepdim=True)).long().clamp_max(2)
        single = source.gather(1, idx.expand_as(label))
        x0 = torch.where(u < 0.5, single, label) * 2 - 1
        return F.l1_loss(net(s.add_noise(x0, t, noise), t), x0)
    with torch.no_grad():
        clean = mean_source(source)
        if target_mode == 'sharp':
            clean = torch.lerp(clean, label, torch.rand(len(batch), 1, 1, 1, device=batch.device) * 0.85)
        noisy = s.add_noise(clean * 2 - 1, t, noise)
        estimate = prior(noisy, t).clamp(-1, 1) * 0.5 + 0.5
    return correction_loss(net, batch, scale, t, estimate, detail, criterion)


def correction_loss(net, batch, scale, t, estimate, detail, criterion):
    y = net(batch[:, :3], estimate, t, scale)
    if criterion is not None:
        return criterion(y, batch[:, 3:4], batch[:, 4:]).mean()
    return lcr_loss(y, batch[:, 3:4], detail)


def split_batches(order, batch_size):
    if len(order) % batch_size == 1:
        return order.tensor_split(math.ceil(len(order) / batch_size))
    return order.split(batch_size)


def epoch_batches(
    data, order, scales, batch_size, crop, replay_groups, schedule, prior, teacher, amp,
    aug_mode='dihedral', eta=1.0
):
    chunks = split_batches(order, batch_size)
    replay = []
    if replay_groups:
        previous = teacher.training
        teacher.eval()
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            for inds in split_batches(order[:replay_groups], batch_size):
                batch = patches(data[inds], crop, aug_mode)
                labels = scales[inds]
                states = collect_replay(schedule, prior, teacher, batch, labels, eta=eta)
                replay.extend((batch, labels, state) for state in states)
        teacher.train(previous)
    start = 0
    for i, inds in enumerate(chunks, start=1):
        yield patches(data[inds], crop, aug_mode), None if scales is None else scales[inds], None
        end = i * len(replay) // len(chunks)
        yield from replay[start:end]
        start = end


@torch.no_grad()
def validate(stage, net, prior, s, data, batch_size, preview, amp, detail=False, criterion=None, eta=1.0):
    previous = net.training
    net.eval()
    g = torch.Generator(device=data.device).manual_seed(1771)
    losses = []
    baseline = []
    images = []
    scales = scale_labels(len(data) // (2 * len(SCALES)), data.device) if stage == 'lcr' else None
    for offset in range(0, len(data), batch_size):
        batch = data[offset : offset + batch_size]
        source, target = batch[:, :3].float(), batch[:, 3:4].float()
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            if stage == 'prior':
                t = torch.randint(100, (len(batch),), device=data.device, generator=g)
                noise = torch.randn(target.shape, device=data.device, generator=g)
                xt = s.add_noise(2 * target - 1, t, noise)
                y = (net(xt, t).clamp(-1, 1) + 1) / 2
                base = (xt.clamp(-1, 1) + 1) / 2
            else:
                y = s.sample(
                    prior,
                    net,
                    source,
                    steps=6, eta=eta,
                    generator=g,
                    scale=scales[offset : offset + len(batch)],
                )
                base = mean_source(source)
        for estimates, dest in [(y, losses), (base, baseline)]:
            if criterion is not None:
                dest.append(criterion(estimates, target, batch[:, 4:]))
            elif stage == 'lcr':
                dest.append(reconstruction_error(estimates, target, detail))
            else:
                dest.append((estimates - target).abs().mean((1, 2, 3)))
        images.append(torch.cat([base, y, target], 3))
    panels = torch.cat(images)
    pick = torch.linspace(0, len(panels) - 1, 6).long()
    grid = panels[pick].flatten(0, 2).mul(255).round().byte().cpu().numpy()
    if not cv2.imwrite(str(preview), grid):
        raise OSError(preview)
    net.train(previous)
    return torch.cat(losses).mean().item(), torch.cat(baseline).mean().item()


def log(*args, **kwargs):
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(*args, **kwargs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['prior', 'lcr'])
    p.add_argument('--data', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--run', type=Path, default=Path('runs/experiment'))
    p.add_argument('--epochs', type=int)
    p.add_argument(
        '--schedule-epochs', type=int, help='Original cosine schedule length when stopping early'
    )
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--crop', type=int, default=128)
    p.add_argument('--lr', type=float)
    p.add_argument('--seed', type=int, default=3407)
    p.add_argument('--validate-every', type=int)
    p.add_argument('--variant', choices=VARIANTS, default='baseline')
    p.add_argument(
        '--objective', choices=['em', 'detail', 'multi', 'balanced', 'aligned', 'perceptual', 'sharp']
    )
    p.add_argument(
        '--source-weight',
        type=float,
        help='Source SSIM weight for aligned or perceptual (default .05)',
    )
    p.add_argument(
        '--detail-bias',
        type=float,
        default=0.0,
        help='Fraction of SSIM weight allocated by source detail',
    )
    p.add_argument(
        '--feature-weight', type=float, help='VGG feature weight for perceptual (default .025)'
    )
    p.add_argument(
        '--smooth-features',
        action='store_true',
        help='Suppress two-pixel grids in feature supervision',
    )
    p.add_argument(
        '--source-features',
        action='store_true',
        help='Average VGG distances over the active HR modalities',
    )
    p.add_argument(
        '--grid-weight',
        type=float,
        default=0.0,
        help='Local grid error weight for multiscale objectives',
    )
    p.add_argument(
        '--chroma',
        choices=CHROMA_MODES,
        default='legacy',
        help='Display recipe saved with LCR weights',
    )
    p.add_argument('--ema', type=float, default=0.0, help='EMA decay for evaluation and export')
    p.add_argument(
        '--replay-groups',
        type=int,
        default=0,
        help='Additional 100-step training trajectories per epoch',
    )
    p.add_argument(
        '--extra-x8',
        type=float,
        default=0.0,
        help='Fraction of x8 samples to repeat, weighted by difficulty',
    )
    p.add_argument(
        '--full-epochs', type=int, default=0, help='Use uncropped 256px images in the last N epochs'
    )
    p.add_argument('--full-batch', type=int, default=8)
    split_args = p.add_mutually_exclusive_group()
    split_args.add_argument(
        '--all-data',
        action='store_true',
        help='Train on every group and export final weights without model selection',
    )
    split_args.add_argument(
        '--pet-holdout',
        type=int,
        choices=[25, 41],
        help='Move an entire dual-modality training series into validation',
    )
    p.add_argument('--resume', action='store_true')
    p.add_argument(
        '--refine-from', type=Path, help='Initialize both networks from a matching experiment'
    )
    p.add_argument('--fp32', action='store_true')
    p.add_argument('--target-mode', choices=('em', 'sharp'), default='em')
    p.add_argument('--aug-mode', choices=('dihedral', 'hflip', 'none'), default='dihedral')
    p.add_argument('--prior-width', type=int, default=64)
    p.add_argument('--prior-depth', type=int, default=3)
    p.add_argument('--v-pred', action='store_true')
    p.add_argument('--lcr-width', type=int, default=24)
    p.add_argument('--deep-wavelet', action='store_true')
    p.add_argument('--eta', type=float, default=1.0)
    p.add_argument('--bicubic-ratio', type=float, default=1.0)
    p.add_argument('--low-t-prob', type=float, default=0.0)
    p.add_argument('--adaptive-replay', action='store_true',
                   help='Reduce 192 replay groups to 96 after an epoch over 20 seconds')
    p.add_argument('--fft-weight', type=float, default=0.0)
    args = p.parse_args()
    if not all(0 <= v <= 1 for v in (args.eta, args.bicubic_ratio, args.low_t_prob)):
        p.error('eta, bicubic-ratio and low-t-prob must be in [0, 1]')
    stage = args.stage
    args.objective = args.objective or ('detail' if args.refine_from else 'em')
    if (args.source_weight is not None or args.detail_bias) and args.objective not in (
        'aligned',
        'perceptual', 'sharp',
    ):
        p.error('Source SSIM options require aligned, perceptual or sharp.')
    if not 0 <= args.detail_bias <= 1:
        p.error('--detail-bias must be in [0, 1].')
    if (
        args.feature_weight is not None or args.smooth_features or args.source_features
    ) and args.objective not in ('perceptual', 'sharp'):
        p.error('Feature options require perceptual or sharp.')
    if args.grid_weight and args.objective in ('em', 'detail'):
        p.error('--grid-weight requires a multiscale objective.')
    if any(
        v is not None and (not math.isfinite(v) or v < 0)
        for v in (args.source_weight, args.feature_weight, args.grid_weight, args.fft_weight)
    ):
        p.error('Loss weights must be finite and nonnegative.')
    if args.objective in ('aligned', 'perceptual', 'sharp') and args.source_weight is None:
        args.source_weight = 0.05
    if args.objective == 'perceptual' and args.feature_weight is None:
        args.feature_weight = 0.025
    detail = args.objective == 'detail'
    if args.refine_from and (stage != 'lcr' or args.refine_from.resolve() == args.run.resolve()):
        p.error('Refinement requires lcr and a separate output directory.')
    if stage == 'prior' and (
        args.variant != 'baseline'
        or args.objective != 'em'
        or args.extra_x8
        or args.replay_groups
        or args.ema
        or args.full_epochs
        or args.chroma != 'legacy'
    ):
        p.error('Adaptive options apply only to lcr.')
    epochs = args.epochs if args.epochs is not None else (150 if stage == 'prior' else 44)
    if args.schedule_epochs is not None and args.schedule_epochs < epochs:
        p.error('--schedule-epochs must be at least --epochs.')
    every = (
        args.validate_every if args.validate_every is not None else (10 if stage == 'prior' else 4)
    )
    lr = args.lr or (5e-4 if stage == 'prior' else 4e-4)
    if args.crop % 16 or not 32 <= args.crop <= 256:
        p.error('Crop must be a multiple of 16 in [32, 256]')
    if not 0 <= args.ema < 1 or not 0 <= args.extra_x8 <= 1 or args.replay_groups < 0:
        p.error('Invalid EMA decay, oversampling fraction or replay count.')
    if not 0 <= args.full_epochs <= epochs or min(args.batch, args.full_batch, epochs, every) < 1:
        p.error('Invalid batch size, epoch count or validation interval.')
    run = args.run
    run.mkdir(exist_ok=True, parents=True)
    last = run / f'{stage}_last.pt'
    suffix = 'final' if args.all_data else 'best'
    weights = run / f'{stage}_{suffix}.pt'
    if not args.resume and (last.exists() or weights.exists()):
        p.error('Checkpoint exists. Use --resume or a new --run.')
    world = int(os.environ.get('WORLD_SIZE', '1'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    device = torch.device('cuda', local_rank)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl', device_id=device)
        if args.replay_groups % world:
            p.error('Replay groups must divide evenly across ranks.')
    rank = dist.get_rank() if world > 1 else 0
    primary = rank == 0
    log(
        f'pid={os.getpid()} CUDA_VISIBLE_DEVICES={os.getenv("CUDA_VISIBLE_DEVICES", "default")} '
        f'{torch.cuda.get_device_name(0)}, {args}',
        flush=True,
    )
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    amp = not args.fp32
    s = Schedule(device)
    architecture = (dict(width=args.prior_width, depth=args.prior_depth, v_pred=args.v_pred)
                    if stage == 'prior' else
                    dict(width=args.lcr_width, variant=args.variant, deep_wavelet=args.deep_wavelet))
    net = (ContMixNet(**architecture) if stage == 'prior' else LCR(**architecture)).to(
        device, memory_format=torch.channels_last
    )
    start, best = 0, math.inf
    rows = training_splits(args.data, args.all_data, args.pet_holdout)
    manifest = run / 'split.json'
    serialized = json.dumps(rows, indent=2)
    if manifest.exists() and manifest.read_text() != serialized:
        raise ValueError('Dataset manifest changed')
    if args.refine_from and (args.refine_from / 'split.json').read_text() != serialized:
        raise ValueError('Cannot refine with a different split')
    if world > 1:
        dist.barrier()
    prior = None
    if stage == 'lcr':
        if args.refine_from and not args.resume:
            if primary:
                initialize_refinement(args.refine_from, run, net, suffix)
            if world > 1:
                dist.barrier()
        state = torch.load(run / f'prior_{suffix}.pt', map_location='cpu', weights_only=True)
        prior = ContMixNet(state.get('width', 64), state.get('depth', 3), state.get('v_pred', False))
        prior.load_state_dict(state['model'])
        prior.to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
    model = DistributedDataParallel(net, device_ids=[local_rank]) if world > 1 else net
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, foreach=True)
    ema = EMA(net, args.ema) if args.ema else None
    export = ema.model if ema else net
    metadata = dict(**architecture, target_mode=args.target_mode)
    if stage == 'lcr':
        metadata.update(chroma=args.chroma, eta=args.eta)
    config = dict(vars(args), world_size=world, epochs=epochs, lr=lr, validate_every=every)
    config_file = run / f'{stage}_config.json'
    if args.resume and config_file.exists():
        old = json.loads(config_file.read_text())
        new = json.loads(json.dumps(config, default=str))
        changed = [k for k, v in old.items() if k != 'resume' and v != new.get(k)]
        if changed:
            p.error(f'Resume requires the same configuration. Changed: {changed}')
    if world > 1:
        dist.barrier()
    if primary:
        config_file.write_text(json.dumps(config, default=str, indent=2))
        manifest.write_text(serialized)
    log(
        f'{sum(p.numel() for p in net.parameters()):,} parameters, {epochs} epochs, lr={lr}, '
        f'splits={list(map(len, rows.values()))}',
        flush=True,
    )
    include_hr = args.objective in ('balanced', 'aligned', 'perceptual', 'sharp')
    train_data = cache(args.data, rows['train'], stage, device, include_hr, args.target_mode)
    scales = scale_labels(len(rows['train']), device) if stage == 'lcr' else None
    val_data = None if args.all_data else cache(args.data, rows['val'], stage, device, include_hr, args.target_mode)
    difficulty = hard_examples(train_data, scales) if args.extra_x8 else None
    criterion = None
    if args.objective not in ('em', 'detail'):
        keys = (
            'source_weight',
            'feature_weight',
            'grid_weight', 'fft_weight',
            'smooth_features',
            'source_features',
            'detail_bias',
        )
        loss_kwargs = {k: vars(args)[k] for k in keys if vars(args)[k] is not None}
        criterion = FusionLoss(args.objective, train_data, **loss_kwargs)
        log('Training-set calibration:', criterion.normalizers.tolist(), flush=True)
    if args.replay_groups > len(train_data):
        p.error('More replay groups than training samples.')
    if args.resume:
        state = torch.load(last, map_location='cpu', weights_only=True)
        if state.get('detail', False) != detail or state.get('variant', 'baseline') != args.variant:
            p.error('Mismatched model or objective at resume.')
        net.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        if ema:
            ema.load_state_dict(state['ema'])
        start, best = state['epoch'], state['best']
        torch.set_rng_state(state['rng'])
        torch.cuda.set_rng_state(state['cuda_rng'])
    log(
        f'Cached {len(train_data)} train / {0 if val_data is None else len(val_data)} validation images',
        flush=True,
    )
    validation_batch = min(12, args.batch)
    replay_groups = state.get('next_replay', args.replay_groups) if args.resume else args.replay_groups
    for epoch in range(start + 1, epochs + 1):
        begin = time.monotonic()
        factor = lr_factor(epoch, epochs, args.schedule_epochs)
        optimizer.param_groups[0]['lr'] = lr * factor
        losses = []
        model.train()
        if world > 1:
            torch.manual_seed(args.seed + epoch * world + rank)
        ratio = args.bicubic_ratio if stage == 'lcr' else 1.0
        order = training_order(len(train_data), device, difficulty, args.extra_x8, ratio)
        if world > 1:
            dist.broadcast(order, src=0)
        half = len(train_data) // 2
        unique = order.unique()
        covered = unique[unique >= half] if ratio < 1 else unique
        if covered.numel() != (half if ratio < 1 else len(train_data)):
            raise RuntimeError('Incomplete training coverage')
        full = epoch > epochs - args.full_epochs
        crop, batch_size = (256, args.full_batch) if full else (args.crop, args.batch)
        if len(order) % world:
            order = torch.cat([order, order[:(-len(order)) % world]])
        global_count = len(order)
        local_order = order[rank::world]
        batches = epoch_batches(
            train_data, local_order, scales, batch_size, crop, replay_groups // world, s, prior, export, amp,
            args.aug_mode, args.eta
        )
        samples = 0
        for batch, scale, replay in batches:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                loss = train_loss(stage, model, prior, s, batch, detail, scale, criterion, replay,
                                  args.low_t_prob, args.target_mode)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            if ema:
                ema.update(net)
            losses.append(loss.detach() * len(batch))
            samples += len(batch)
        total = torch.stack(losses).sum()
        if world > 1:
            dist.all_reduce(total)
            samples *= world
            if ema:
                for buffer in export.buffers():
                    dist.broadcast(buffer, src=0)
        train = total.item() / samples
        if not math.isfinite(train):
            raise FloatingPointError(f'Non-finite loss at epoch {epoch}')
        metrics = dict(
            epoch=epoch,
            train=train,
            samples=samples,
            updates=len(losses),
            unique=len(unique),
            repeated_x8=round(args.extra_x8 * len(train_data) / 3),
            replay=samples - global_count,
            crop=crop,
            seconds=round(time.monotonic() - begin, 2),
            lr=lr * factor,
            peak_MB=torch.cuda.max_memory_allocated() // 2**20,
        )
        metrics['replay_groups'] = replay_groups
        if args.adaptive_replay and replay_groups == 192 and metrics['seconds'] > 20:
            replay_groups = 96
        if world > 1:
            count = torch.tensor(replay_groups, device=device)
            dist.broadcast(count, src=0)
            replay_groups = int(count.item())
            if not primary:
                continue
        checkpoint_due = epoch == 1 or epoch % every == 0 or epoch == epochs
        if checkpoint_due and val_data is not None:
            val, baseline = validate(
                stage,
                export,
                prior,
                s,
                val_data,
                validation_batch,
                run / f'{stage}_{epoch:03d}.png',
                amp,
                detail,
                criterion, args.eta,
            )
            if not math.isfinite(val):
                raise FloatingPointError('Invalid validation loss')
            if val < best:
                best = val
                save_checkpoint(
                    weights, dict(epoch=epoch, model=export.state_dict(), val=val, **metadata)
                )
            metrics.update(val=val, baseline=baseline, best=best, val_batch=validation_batch)
        if checkpoint_due:
            if args.all_data and epoch == epochs:
                save_checkpoint(
                    weights,
                    dict(
                        epoch=epoch, model=export.state_dict(), groups=len(rows['train']), **metadata
                    ),
                )
            save_checkpoint(
                last,
                dict(
                    epoch=epoch,
                    model=net.state_dict(),
                    best=best,
                    ema=ema.state_dict() if ema else None,
                    detail=detail,
                    next_replay=replay_groups,
                    optimizer=optimizer.state_dict(),
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),
                    **metadata,
                ),
            )
        print(json.dumps(metrics), flush=True)
        with (run / f'{stage}.jsonl').open('a') as f:
            f.write(json.dumps(metrics) + '\n')


if __name__ == '__main__':
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
