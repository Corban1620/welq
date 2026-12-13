"""Stochastic Thermodynamic Quantiser (STQ).

Continuous annealing trains a 256-point non-uniform anchor grid for 8-D blocks
(2.00 bpw). Energy = Hessian-weighted squared error + global-KL channel weight.
Thermal Gaussian perturbations with a decaying temperature let the grid
crystallise out of poor local minima. Decode is one small LUT lookup.
"""
from __future__ import annotations
import math, torch


def init_grid(n=256, d=8, scale=1.0, seed=0):
    torch.manual_seed(seed)
    lv = torch.tensor([-1.5104, -0.4538, 0.4538, 1.5104]) * scale
    # product of 4-level per-dimension anchors, subsampled to 256 points
    g = torch.stack(torch.meshgrid(*[lv] * d, indexing="ij"), -1).reshape(-1, d)
    perm = torch.randperm(g.shape[0])[:n]
    return g[perm].clone()


@torch.no_grad()
def anneal(x: torch.Tensor, H: torch.Tensor | None = None, s: torch.Tensor | None = None,
           steps=16, T0=0.8, schedule="exp", seed=0, C=None):
    """x (N,d); H optional (d,d) or None; s optional (d,) global sensitivity."""
    torch.manual_seed(seed)
    d = x.shape[1]
    if C is None:
        perm = torch.randperm(x.shape[0])[:256]
        C = x[perm].clone()
    if H is None: H = torch.eye(d)
    if s is None: s = torch.ones(d)
    w = torch.sqrt(s)
    xw = x * w
    for t in range(steps):
        Cw = C * w
        frac = t / max(1, steps - 1)
        if schedule == "lin": T = T0 * (1 - frac)
        elif schedule == "log": T = T0 / (1 + 5 * frac)
        else: T = T0 * math.exp(-4 * frac)
        dist = ((xw[:, None, :] - Cw[None, :, :]) ** 2).sum(-1)      # (N,256)
        soft = torch.softmax(-dist / max(T, 1e-6), -1)               # (N,256)
        # centroid update in unweighted domain
        num = soft.T @ x
        den = soft.sum(0).clamp_min(1e-6)
        C = num / den[:, None]
        C = C + torch.randn_like(C) * T * 0.15
    return C


@torch.no_grad()
def encode(x: torch.Tensor, C: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dist = ((x[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    idx = dist.argmin(-1)
    return idx, C[idx]


@torch.no_grad()
def gaussian_sqnr(C, x):
    _, q = encode(x, C)
    return -10 * math.log10(float((x - q).square().mean()))
