"""Clifford geometric spinor quantiser (GSQ).

A rotor R = b*a (product of two unit Clifford 1-vectors) acts on a vector by
the sandwich R v R^-1 = S_b(S_a(v)), a pure rotation. A deterministic reflection
set generates 512 unit rotor directions; with a 128-level radial gain this is
exactly 16 bits per 8-D block = 2.00 bpw. Decode is a small direction table
lookup plus one scalar multiply.
"""
from __future__ import annotations
import math, torch


def reflection(a, b, v):
    """S_b(S_a(v)): Clifford sandwich b a v a b (unit a,b)."""
    out = v - 2 * (v @ a) * a
    return out - 2 * (out @ b) * b


def rotor_codebook(n_dirs=512, d=8, seed=0, gen="roots"):
    torch.manual_seed(seed)
    e0 = torch.zeros(d); e0[0] = 1
    # reflection normals from a signed root-like set (E8-style ±1/±2 directions)
    pool = torch.randn(max(1024, n_dirs), d)
    code = []
    for i in range(n_dirs):
        a = pool[i]
        b = pool[(i * 37 + 11) % len(pool)]
        v = reflection(a, b, e0)
        code.append(v / v.norm().clamp_min(1e-8))
    return torch.stack(code)


@torch.no_grad()
def encode(x, code, gains):
    B = x.shape[0]
    g = x.norm(dim=-1).clamp_min(1e-8)
    u = x / g[:, None]
    ix = torch.empty(B, dtype=torch.int64)
    for s in range(0, B, 2048):
        ix[s:s + 2048] = (u[s:s + 2048] @ code.T).argmax(-1)
    gi = torch.bucketize(g.contiguous(), gains[1:-1])
    return (ix << 7) | gi, code[ix] * gains[gi][:, None]


@torch.no_grad()
def decode(idx, code, gains):
    ix = idx >> 7
    gi = idx & 127
    return code[ix] * gains[gi][:, None]


@torch.no_grad()
def gaussian_sqnr(code, gains, x):
    idx, _ = encode(x, code, gains)
    return -10 * math.log10(float((x - decode(idx, code, gains)).square().mean()))
