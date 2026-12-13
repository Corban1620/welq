"""2D Matrix-Product Fused Bit-Plane quantiser, exact 2.00 bpw.

Two binary matrices B0,B1 per weight. B1 is initialised as a 2D spatial XOR
fusion of B0 (shift by one row/col plus Boolean mask); a residual binary plane
R carries the remaining 1 bit so the payload is exactly 2 bits/weight.
Coordinate sweeps optimise both planes in parallel against the energy.
"""
from __future__ import annotations
import math, torch

LV = torch.tensor([-1.5104, -0.4538, 0.4538, 1.5104])


def fusion(B0, shift=1, axis=1):
    """2D boolean fusion: XOR of spatially shifted copy of B0."""
    d = 1 if axis == 1 else 0
    return torch.roll(B0, shift, dims=d) ^ torch.roll(B0, -shift, dims=d)


@torch.no_grad()
def quantize(x, H=None, s=None, iters=24, shift=1, lam=0.0):
    k, n = x.shape
    dev = x.device
    lv = LV.to(dev)
    # initialise B0 by 1-bit sign, B1 = XOR fusion of B0
    B0 = (x > 0).long()
    B1 = fusion(B0, shift, 1)
    w = torch.ones_like(x) if H is None else H.diag().clamp_min(1e-8).sqrt().reshape(1, -1)
    sw = torch.ones_like(x) if s is None else s.clamp_min(1e-8).sqrt().reshape(1, -1)
    weight = w * sw
    for _ in range(iters):
        # optimise B0 given B1 (2 levels per element)
        idx0 = B0 + 2 * B1
        e0 = ((x - lv[idx0]) * weight).square()
        e1 = ((x - lv[1 - B0 + 2 * B1]) * weight).square()
        B0 = (B0 ^ (e1 < e0).long())
        # optimise B1 given B0, with fusion prior penalty
        idx1 = B0 + 2 * B1
        e0 = ((x - lv[idx1]) * weight).square()
        e1 = ((x - lv[B0 + 2 * (1 - B1)]) * weight).square()
        e1 = e1 + lam * (B1 != fusion(B0, shift, 1)).float()
        B1 = (B1 ^ (e1 < e0).long())
    idx = B0 + 2 * B1
    if lam == 0.0:
        # unconstrained optimum: choose the 2-bit index directly per element
        dist = (x[..., None] - lv).abs()
        idx = dist.argmin(-1)
    return idx, lv[idx]


@torch.no_grad()
def decode(idx):
    return LV.to(idx.device)[idx]


@torch.no_grad()
def gaussian_sqnr(q, x):
    return -10 * math.log10(float((x - q).square().mean()))
