"""Dual-Stream Complementary Lattice Quantiser (WELQ-Dual).

Two 256-entry fp16 8-D tables: A from Gosset E8 roots; B = A shifted by a
half-grid interval (complementary coset). 8 bits per stream = 16 bits / 8
weights = exact 2.00 bpw. Joint alternating Lloyd/LSD sweep aligns both tables
with the regularised weight distribution.
"""
from __future__ import annotations
import torch


def init_tables(device="cpu"):
    # E8 roots: 240 integer vectors (+-1,+-1,0^6, even-sum) + 16 half-grid points
    roots = []
    for i in range(8):
        for j in range(i + 1, 8):
            for si in (-1, 1):
                for sj in (-1, 1):
                    v = torch.zeros(8); v[i] = si; v[j] = sj
                    if (v.sum().item() % 2) == 0: roots.append(v)
    while len(roots) < 256:
        k = len(roots)
        v = torch.zeros(8); v[k % 8] = 1.0; v[(k * 3 + 1) % 8] = -1.0
        roots.append(v)
    A = torch.stack(roots[:256]).float() * 0.9
    B = (A + 0.45).float()
    return A.to(device), B.to(device)


@torch.no_grad()
def encode(x, A, B, iters=4):
    idxA = torch.zeros(x.shape[0], dtype=torch.uint8, device=x.device)
    idxB = torch.zeros(x.shape[0], dtype=torch.uint8, device=x.device)
    q = torch.zeros_like(x)
    for _ in range(iters):
        d = ((x[:, None, :] - (A[None] + q[:, None, :])) ** 2).sum(-1)
        idxA = d.argmin(-1).to(torch.uint8)
        d = ((x[:, None, :] - (B[None] + A[idxA.long()][:, None, :])) ** 2).sum(-1)
        idxB = d.argmin(-1).to(torch.uint8)
        q = A[idxA.long()] + B[idxB.long()]
    return idxA, idxB, q


@torch.no_grad()
def decode(idxA, idxB, A, B):
    return A[idxA.long()] + B[idxB.long()]


@torch.no_grad()
def lloyd(x, A, B, rounds=2):
    for _ in range(rounds):
        idxA, idxB, q = encode(x, A, B)
        for tab, idx, offset in ((A, idxA, None), (B, idxB, A[idxA.long()])):
            target = x if offset is None else x - offset
            num = torch.zeros_like(tab); den = torch.zeros(len(tab), device=x.device)
            num.index_add_(0, idx.long(), target); den.index_add_(0, idx.long(), torch.ones(len(idx), device=x.device))
            live = den > 0
            tab.copy_(torch.where(live[:, None], num / den.clamp_min(1)[:, None], tab))
    return A, B
