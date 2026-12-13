"""Wavefront-Permuted Bit-Slicing (WPBS), 2.00 bpw.

32x32 tiles map one row per RDNA4 wavefront lane. Two binary planes are
optimised by alternating row sweeps and transposed (wave-shuffled) column
sweeps over the same tile. Decode is a 4-level lookup from the two bits.
"""
from __future__ import annotations
import math, torch

LV = torch.tensor([-1.5104, -0.4538, 0.4538, 1.5104])


@torch.no_grad()
def quantize_tiles(x, w=None, iters=12):
    """x (B,32,32); w (B,32) row weights or None -> bits (B,32,32,2), recon."""
    B = x.shape[0]; dev = x.device
    lv = LV.to(dev)
    if w is None: w = torch.ones(B, 32, device=dev)
    wt = w[:, :, None]
    B0 = (x > 0).long(); B1 = (x > 0).long() ^ (x.abs() > 0.9).long()
    def plane(b0, b1): return lv[b0 + 2 * b1]
    for it in range(iters):
        # horizontal (per-lane) sweep
        for b in (0, 1):
            alt = 1 - b
            cur = plane(B0, B1) if b == 0 else plane(B0, B1)
            idx = B0 if b == 0 else B1
            alt_b0 = (1 - B0) if b == 0 else B0
            alt_b1 = B1 if b == 0 else (1 - B1)
            e0 = ((x - cur) * wt).square()
            e1 = ((x - lv[alt_b0 + 2 * alt_b1]) * wt).square()
            flip = e1 < e0
            if b == 0: B0 = B0 ^ flip.long()
            else: B1 = B1 ^ flip.long()
        # vertical sweep = register transposition of the 32x32 tile
        B0t = B0.transpose(1, 2).contiguous(); B1t = B1.transpose(1, 2).contiguous()
        xt = x.transpose(1, 2).contiguous(); wt_t = wt.transpose(1, 2).contiguous()
        for b in (0, 1):
            cur = lv[B0t + 2 * B1t]
            alt_b0 = (1 - B0t) if b == 0 else B0t
            alt_b1 = B1t if b == 0 else (1 - B1t)
            e0 = ((xt - cur) * wt_t).square()
            e1 = ((xt - lv[alt_b0 + 2 * alt_b1]) * wt_t).square()
            flip = e1 < e0
            if b == 0: B0t = B0t ^ flip.long()
            else: B1t = B1t ^ flip.long()
        B0 = B0t.transpose(1, 2).contiguous(); B1 = B1t.transpose(1, 2).contiguous()
    return torch.stack([B0, B1], -1).to(torch.uint8), plane(B0, B1)


@torch.no_grad()
def decode(bits):
    return LV.to(bits.device)[bits[..., 0].long() + 2 * bits[..., 1].long()]


@torch.no_grad()
def gaussian_sqnr(bits, x):
    return -10 * math.log10(float((x - decode(bits)).square().mean()))
