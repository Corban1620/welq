"""STQ: two annealed 4-D sub-grids of 256 points = 2^16 per 8 weights (2.00 bpw)."""
from __future__ import annotations
import math, torch


@torch.no_grad()
def anneal_product(x, H=None, s=None, steps=24, T0=0.8, schedule="exp", seed=0, Cs=None):
    torch.manual_seed(seed)
    N = x.shape[0]
    if H is None: H = torch.eye(4)
    if s is None: s = torch.ones(4)
    w = torch.sqrt(s)
    groups = x.reshape(N, 2, 4)
    if Cs is None:
        Cs = [groups[:, g][torch.randperm(N)[:256]].clone() for g in range(2)]
    for t in range(steps):
        frac = t / max(1, steps - 1)
        if schedule == "lin": T = T0 * (1 - frac)
        elif schedule == "log": T = T0 / (1 + 4 * frac)
        else: T = T0 * math.exp(-3.5 * frac)
        for g in range(2):
            Cg = Cs[g]
            xg = groups[:, g]
            dist = ((xg[:, None, :] * w - (Cg * w)[None, :, :]) ** 2).sum(-1)
            soft = torch.softmax(-dist / max(T, 1e-4), -1)
            num = soft.T @ xg
            den = soft.sum(0).clamp_min(1e-6)
            Cs[g] = num / den[:, None] + torch.randn_like(Cg) * T * 0.05
    return Cs


@torch.no_grad()
def encode_product(x, Cs):
    N = x.shape[0]
    groups = x.reshape(N, 2, 4)
    idx = torch.empty((N, 2), dtype=torch.int64)
    q = torch.empty_like(groups)
    for g in range(2):
        dist = ((groups[:, g][:, None, :] - Cs[g][None, :, :]) ** 2).sum(-1)
        idx[:, g] = dist.argmin(-1)
        q[:, g] = Cs[g][idx[:, g]]
    return idx, q.reshape(N, 8)


@torch.no_grad()
def gaussian_sqnr(Cs, x):
    _, q = encode_product(x, Cs)
    return -10 * math.log10(float((x - q).square().mean()))
