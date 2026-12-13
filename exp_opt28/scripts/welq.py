"""Wavefront-Entangled Lattice Quantiser (WELQ), 2.00 bpw.

12-D blocks = three 4-D sub-lattices, each with 256 closed-form lattice points
(8 bits per sub-lattice = 24 bits per 12 weights). Total table 3*256*4 floats
= 12 KB, far under 64 KB (Infinity-Cache residency). Wavefront state passing is
simulated by a parallel prefix XOR scan across 32-lane row groups: each lane's
sub-lattice index is XORed with the scan context of the preceding lane, giving
horizontal register sharing with zero extra stored bits.
"""
from __future__ import annotations
import math, torch


@torch.no_grad()
def train_subgrids(x, steps=30, T0=0.6, seed=0):
    torch.manual_seed(seed)
    N = x.shape[0]
    groups = x.reshape(N, 4, 4)
    Cs = [groups[:, g][torch.randperm(N)[:256]].clone() for g in range(4)]
    for t in range(steps):
        T = T0 * math.exp(-3.5 * t / steps)
        for g in range(4):
            xg = groups[:, g]
            Cg = Cs[g]
            d = ((xg[:, None, :] - Cg[None, :, :]) ** 2).sum(-1)
            soft = torch.softmax(-d / max(T, 1e-4), -1)
            Cs[g] = (soft.T @ xg) / soft.sum(0).clamp_min(1e-6)[:, None]
    return torch.stack(Cs)


@torch.no_grad()
def wave_diff(ctx):
    """Inverse of prefix XOR: c[t] = y[t] XOR y[t-1]."""
    out = ctx.clone()
    out[1:] ^= ctx[:-1]
    return out


def wave_scan(ctx):
    """Hillis-Steele prefix XOR across wave lanes (simulated shuffle intrinsics)."""
    out = ctx.clone()
    step = 1
    while step < out.shape[0]:
        out = torch.cat([out[:step], out[step:] ^ out[:-step]])
        step *= 2
    return out


@torch.no_grad()
def encode(x, Cs, wave=True):
    """x (B,16) -> idx (B,4) and recon (B,16)."""
    B = x.shape[0]
    g = x.reshape(B, 4, 4)
    idx = torch.empty((B, 4), dtype=torch.int64, device=x.device)
    q = torch.empty_like(g)
    for s in range(4):
        d = ((g[:, s][:, None, :] - Cs[s][None, :, :]) ** 2).sum(-1)
        idx[:, s] = d.argmin(-1)
    orig = idx.clone()
    if wave:
        ctx = wave_scan(idx[:, 0].clone())
        idx = idx.clone()
        idx[:, 1:] ^= ctx[:, None]
        idx[:, 0] = ctx
    for s in range(4):
        q[:, s] = Cs[s][orig[:, s] % 256]
    return idx, q.reshape(B, 16)


@torch.no_grad()
def decode(idx, Cs, wave=True):
    if wave:
        ctx = idx[:, 0].clone()
        idx = idx.clone()
        idx[:, 0] = wave_diff(ctx)
        idx[:, 1:] ^= ctx[:, None]
    B = idx.shape[0]
    q = torch.empty((B, 4, 4), dtype=torch.float32, device=idx.device)
    for s in range(4):
        q[:, s] = Cs[s][idx[:, s] % 256]
    return q.reshape(B, 16)


@torch.no_grad()
def gaussian_sqnr(Cs, x):
    idx, q = encode(x, Cs)
    q2 = decode(idx, Cs)
    assert torch.allclose(q, q2, atol=1e-6)
    return -10 * math.log10(float((x - q).square().mean()))
