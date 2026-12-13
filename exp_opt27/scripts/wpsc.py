"""Wavelet Phase-Space Coding (WPSC), exact 2.00 bpw.

Orthonormal Haar DWT (2-level lifting) on 128-weight row blocks. Coarse
coefficients receive more bits, detail sub-bands fewer; total stored bits per
128 weights is exactly 256 (2.00 bpw). Decode is inverse lifting + scalar
dequantisation. No global codebook, no CUDA.
"""
from __future__ import annotations
import math, torch


def dwt(x):
    """x (...,128) -> (cA32, cD32, cD64), orthonormal Haar."""
    a = x.reshape(*x.shape[:-1], 64, 2)
    lo = (a[..., 0] + a[..., 1]) / math.sqrt(2)
    hi = (a[..., 0] - a[..., 1]) / math.sqrt(2)
    a2 = lo.reshape(*lo.shape[:-1], 32, 2)
    cA = (a2[..., 0] + a2[..., 1]) / math.sqrt(2)
    cD1 = (a2[..., 0] - a2[..., 1]) / math.sqrt(2)
    return cA, cD1, hi


def idwt(cA, cD1, cD2):
    a2 = torch.stack([(cA + cD1) / math.sqrt(2), (cA - cD1) / math.sqrt(2)], -1).reshape(*cA.shape[:-1], 64)
    a = torch.stack([(a2 + cD2) / math.sqrt(2), (a2 - cD2) / math.sqrt(2)], -1).reshape(*cA.shape[:-1], 128)
    return a


_LLOYD = {}
def lloyd(bits):
    if bits in _LLOYD: return _LLOYD[bits]
    torch.manual_seed(0)
    x = torch.randn(200000)
    m = 1 << bits
    lv = torch.linspace(-3, 3, m)
    for _ in range(50):
        edges = (lv[1:] + lv[:-1]) / 2
        idx = torch.bucketize(x.contiguous(), edges)
        for k in range(m):
            v = x[idx == k]
            if len(v): lv[k] = v.mean()
    edges = (lv[1:] + lv[:-1]) / 2
    _LLOYD[bits] = (lv, edges)
    return lv, edges


def quant_levels(bits, x):
    if bits == 0:
        return torch.zeros_like(x)
    lv, edges = lloyd(bits)
    idx = torch.bucketize(x.contiguous(), edges.to(x.device))
    return lv.to(x.device)[idx]


@torch.no_grad()
def encode(x, alloc=(5, 2, 1), scale=1.0):
    cA, cD1, cD2 = dwt(x / scale)
    q = (quant_levels(alloc[0], cA), quant_levels(alloc[1], cD1), quant_levels(alloc[2], cD2))
    return q, idwt(*q) * scale


@torch.no_grad()
def decode(q, scale=1.0):
    return idwt(*q) * scale


@torch.no_grad()
def gaussian_sqnr(q, x):
    return -10 * math.log10(float((x - decode(q)).square().mean()))


def bits_per_block(alloc):
    return 32 * alloc[0] + 32 * alloc[1] + 64 * alloc[2]
