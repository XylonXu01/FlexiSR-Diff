import torch
import torch.nn.functional as F


def _moments(x, y, filt):
    mx, my, xx, yy, xy = filt(torch.cat((x, y, x * x, y * y, x * y))).chunk(5)
    return mx, my, (xx - mx.square()).clamp_min(0), (yy - my.square()).clamp_min(0), xy - mx * my


def ssim(x, y):
    a, b, vx, vy, cov = _moments(x, y, lambda u: F.avg_pool2d(u, 7, stride=1))
    c1 = 0.01**2
    c2 = 0.03**2 * 48 / 49
    val = (2 * a * b + c1) * (2 * cov + c2) / ((a * a + b * b + c1) * (vx + vy + c2))
    return val.mean((1, 2, 3))
