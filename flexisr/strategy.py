from copy import deepcopy

import torch

from .data import mean_source


class EMA:
    def __init__(self, net, decay):
        self.model = deepcopy(net).eval().requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, net):
        self.updates += 1
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        targets, sources = [], []
        for old, new in zip(self.model.state_dict().values(), net.state_dict().values(), strict=True):
            if old.is_floating_point():
                targets.append(old)
                sources.append(new)
            else:
                old.copy_(new)
        torch._foreach_mul_(targets, decay)
        torch._foreach_add_(targets, sources, alpha=1 - decay)

    def state_dict(self):
        return dict(model=self.model.state_dict(), decay=self.decay, updates=self.updates)

    def load_state_dict(self, state):
        self.model.load_state_dict(state['model'])
        self.decay, self.updates = state['decay'], state['updates']


@torch.no_grad()
def hard_examples(data, scales, provided_boost=1.5):
    errors = []
    for batch in data.split(64):
        diff = mean_source(batch[:, :3].float()) - batch[:, 3:4].float()
        errors.append(diff.abs().mean((1, 2, 3)))
    err = torch.cat(errors)
    w = err / err[scales == 8].mean().clamp_min(1e-6)
    w[len(data) // 2:] *= provided_boost
    return w.clamp(0.25, 3).square() * ((scales == 8).float() + 0.5 * (scales == 4))


def training_order(count, device, difficulty=None, extra_x8=0.0, bicubic_ratio=1.0):
    order = torch.arange(count, device=device)
    if bicubic_ratio < 1:
        half = count // 2
        subset = torch.randperm(half, device=device)[:round(half * bicubic_ratio)]
        order = torch.cat((order[half:], subset))
    if extra_x8:
        n = round(extra_x8 * count / 3)
        if n:
            extra = torch.multinomial(difficulty, n, replacement=False)
            order = torch.cat([order, extra])
    return order[torch.randperm(len(order), device=device)]


@torch.no_grad()
def collect_replay(schedule, prior, teacher, batch, scales, keep=(63, 31, 15, 7, 3, 1, 0), steps=100, eta=1.0):
    if teacher.training or prior.training:
        raise ValueError('Replay requires frozen inference statistics')
    examples = []
    schedule.sample(
        prior,
        teacher,
        batch[:, :3],
        steps=steps,
        scale=scales,
        eta=eta,
        capture=lambda t, ts, y: examples.append((ts, y)) if t in keep else None,
    )
    if len(examples) != len(keep):
        raise ValueError('One or more requested timesteps are absent')
    return examples
