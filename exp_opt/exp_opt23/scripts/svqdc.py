"""Stochastic Vector-Quantised Diffusion Coding (SVQDC), exact 2.00 bpw.

A 16-D block is reconstructed by four inline reverse-diffusion steps
v <- alpha*v + beta*Score_k, k in {0..3}. Each step's 8-bit score index comes
from a 256-entry score table (4 steps * 256 * 16 floats = 64 KB). The initial
state is a deterministic pseudo-random register profile seeded by the block
index, so decode is exactly reproducible. No Viterbi, no LUT search beyond
parallel nearest-score dot products.
"""
from __future__ import annotations
import math, torch


def init_state(B, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(256, d, generator=g)
    return z[torch.arange(B) % 256]


@torch.no_grad()
def train_diffusion(x, steps_train=12, alpha=0.6, beta=0.8, seed=0):
    torch.manual_seed(seed)
    N, d = x.shape
    v0 = init_state(N, d, seed)
    C = []
    v = v0.clone()
    for s in range(4):
        Cs = v[torch.randperm(N)[:256]].clone()
        for _ in range(steps_train):
            target = (x - alpha * v) / beta
            dist = ((target[:, None, :] - Cs[None, :, :]) ** 2).sum(-1)
            idx = dist.argmin(-1)
            for k in range(256):
                sel = idx == k
                if sel.any(): Cs[k] = target[sel].mean(0)
        C.append(Cs)
        v = alpha * v + beta * Cs[idx]
    return torch.stack(C), alpha, beta


@torch.no_grad()
def encode(x, C, alpha=0.6, beta=0.8, seed=0):
    N = x.shape[0]
    v = init_state(N, x.shape[1], seed)
    idx = torch.empty(N, 4, dtype=torch.uint8)
    for s in range(4):
        target = (x - alpha * v) / beta
        dist = ((target[:, None, :] - C[s][None, :, :]) ** 2).sum(-1)
        idx[:, s] = dist.argmin(-1)
        v = alpha * v + beta * C[s][idx[:, s].long()]
    return idx, v


@torch.no_grad()
def decode(idx, C, alpha=0.6, beta=0.8, seed=0):
    N = idx.shape[0]
    v = init_state(N, C.shape[-1], seed)
    for s in range(4):
        v = alpha * v + beta * C[s][idx[:, s].long()]
    return v


@torch.no_grad()
def gaussian_sqnr(C, x, alpha=0.6, beta=0.8):
    idx, q = encode(x, C, alpha, beta)
    q2 = decode(idx, C, alpha, beta)
    assert torch.allclose(q, q2, atol=1e-5)
    return -10 * math.log10(float((x - q).square().mean()))
