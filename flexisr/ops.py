import math

import torch


def timestep_embedding(timesteps, dim, max_period=10000):
    """Sinusoidal time features, adapted from OpenAI guided-diffusion (MIT)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32) / half).to(
        timesteps.device
    )
    angles = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat((angles.cos(), angles.sin()), dim=-1)
    if dim % 2:
        embedding = torch.cat((embedding, torch.zeros_like(embedding[:, :1])), dim=-1)
    return embedding


def smooth_residual(residual):
    h, w = residual.shape[-2:]
    dx = torch.zeros(h, w, dtype=torch.float32, device=residual.device)
    dy = torch.zeros_like(dx)
    dx[0, 0], dx[0, -1] = -1, 1
    dy[0, 0], dy[-1, 0] = -1, 1
    kx = torch.fft.fft2(dx)
    ky = torch.fft.fft2(dy)
    denom = 1 + kx.conj() * kx + ky.conj() * ky
    return torch.fft.ifft2(torch.fft.fft2(residual) / denom).real
