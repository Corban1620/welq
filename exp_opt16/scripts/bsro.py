"""Block-Sparse Residual Overlay quantiser, exact 2.00 bpw.

Per 16 weights: 24-bit base (8 x 2-bit + 8 x 1-bit = 1.50 bpw) plus an 8-bit
combinatorial overlay encoding (position 4b, sign 1b, magnitude 3b) of the
single largest base-quantisation error. Decode is scalar dequant + one sparse
correction: no search, small tables.
"""
from __future__ import annotations
import math, torch

LM4 = torch.tensor([-1.5104, -0.4538, 0.4538, 1.5104])
E4 = torch.tensor([-0.9816, 0.0, 0.9816])
L2 = torch.tensor([-0.9816, 0.9816])


@torch.no_grad()
def encode(x: torch.Tensor, mag_scale=0.5):
    """x (B,16) -> (base_bits (B,24), overlay (B,8) uint8, recon (B,16))."""
    B = x.shape[0]
    q = torch.empty_like(x)
    i4 = torch.bucketize(x[:, :8].contiguous(), E4.to(x.device))
    i2 = (x[:, 8:] > 0).long()
    q[:, :8] = LM4.to(x.device)[i4]
    q[:, 8:] = L2.to(x.device)[i2]
    base_idx = torch.zeros(B, dtype=torch.int64, device=x.device)
    for k in range(8): base_idx |= (i4[:, k] << (2 * k))
    for k in range(8): base_idx |= (i2[:, k] << (16 + k))
    err = x - q
    j = err.abs().argmax(-1)
    sign = (err[torch.arange(B, device=x.device), j] > 0).long()
    mag = torch.clamp((err.abs()[torch.arange(B), j] / mag_scale * 7).round().long(), 0, 7)
    overlay = j | (sign << 4) | ((mag & 7) << 5)         # 4+1+3 = 8 bits
    jj = overlay & 15
    sgn = (overlay >> 4) & 1
    mg = (overlay >> 5) & 7
    corr = torch.where(sgn.bool(), 1.0, -1.0) * (mg.float() / 7) * mag_scale
    q[torch.arange(B), jj] += corr
    return q, overlay, base_idx


@torch.no_grad()
def decode_from_index(base_idx: torch.Tensor, overlay: torch.Tensor, mag_scale=0.5, device="cpu"):
    B = base_idx.shape[0]
    # base_idx packs 24 bits: 2 bits per first 8 weights, 1 bit per last 8
    q = torch.empty((B, 16), device=device)
    for k in range(8):
        q[:, k] = LM4.to(device)[(base_idx >> (2 * k)) & 3]
    for k in range(8):
        q[:, 8 + k] = L2.to(device)[((base_idx >> (16 + k)) & 1).long()]
    j = overlay & 15; sgn = (overlay >> 4) & 1; mg = (overlay >> 5) & 7
    corr = torch.where(sgn.bool(), 1.0, -1.0) * (mg.float() / 7) * mag_scale
    q[torch.arange(B, device=device), j.long()] += corr
    return q


@torch.no_grad()
def gaussian_sqnr(q, x):
    return -10 * math.log10(float((x - q).square().mean()))
