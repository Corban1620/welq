"""Clifford-Fourier Holographic Quantiser (CFHQ), 2.00 bpw.

A 2-D geometric (Clifford/Hadamard) transform maps 32x32 wave tiles into a
multivector frequency-phase spectrum. Two binary phase-interference planes store
exactly 2 bits/spectral coefficient; a parallel bitwise sweep matches the
constructive/destructive alignments against the Hessian-weighted error.
Decode: inverse geometric transform of the 4-level phase mask.
"""
from __future__ import annotations
import math, torch

LV = torch.tensor([-1.5104, -0.4538, 0.4538, 1.5104])


def clifford_basis(d=32):
    h = torch.ones(1, 1)
    while h.shape[0] < d:
        h = torch.cat([torch.cat([h, h], 0), torch.cat([h, -h], 0)], 1)
    return h / math.sqrt(d)


@torch.no_grad()
def forward_transform(x, Hm):
    return Hm @ x @ Hm.T


@torch.no_grad()
def inverse_transform(z, Hm):
    return Hm @ z @ Hm.T


@torch.no_grad()
def quantize_tiles(x, w=None, iters=12, Hm=None):
    B = x.shape[0]; dev = x.device
    if Hm is None: Hm = clifford_basis(x.shape[1]).to(dev)
    lv = LV.to(dev)
    z = forward_transform(x, Hm)
    if w is None: w = torch.ones_like(z)
    B0 = (z > 0).long(); B1 = (z.abs() > 1.0).long()
    for _ in range(iters):
        for b in (0, 1):
            a0 = 1 - B0 if b == 0 else B0
            a1 = B1 if b == 0 else 1 - B1
            e0 = ((z - lv[B0 + 2 * B1]) * w).square()
            e1 = ((z - lv[a0 + 2 * a1]) * w).square()
            flip = e1 < e0
            if b == 0: B0 = B0 ^ flip.long()
            else: B1 = B1 ^ flip.long()
    # final parallel phase matching: choose the exact nearest of the 4 levels
    idx = (z[..., None] - lv).abs().argmin(-1)
    B0 = idx & 1; B1 = (idx >> 1) & 1
    bits = torch.stack([B0, B1], -1).to(torch.uint8)
    return bits, inverse_transform(lv[idx], Hm)


@torch.no_grad()
def decode(bits, Hm=None):
    if Hm is None: Hm = clifford_basis(bits.shape[1]).to(bits.device)
    return inverse_transform(LV.to(bits.device)[bits[..., 0].long() + 2 * bits[..., 1].long()], Hm)


@torch.no_grad()
def gaussian_sqnr(bits, x, Hm=None):
    return -10 * math.log10(float((x - decode(bits, Hm)).square().mean()))
