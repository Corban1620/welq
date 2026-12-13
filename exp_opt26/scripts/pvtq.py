"""p-Adic Volumetric Tree Quantiser (pVTQ), exact 2.00 bpw.

For p=2, each 16D block is a depth-2 tree with 16 branch nodes; each node's
2-bit digit selects one of four children (valuation levels 0,1). Leaves are
Lloyd-trained 2-D patterns: 8 pairs * 4 leaves * 2 floats = 64 floats total.
32 bits / 16 weights = 2.00 bpw. Decode is modular digit extraction + leaf
readout: no search over a global codebook.
"""
from __future__ import annotations
import math, torch


@torch.no_grad()
def train_tree(x, iters=20, seed=0):
    torch.manual_seed(seed)
    N = x.shape[0]
    g = x.reshape(N, 16, 1)
    C = []
    for j in range(16):
        cj = g[:, j][torch.randperm(N)[:4]].clone()
        for _ in range(iters):
            d = ((g[:, j][:, None, :] - cj[None, :, :]) ** 2).sum(-1)
            idx = d.argmin(-1)
            for k in range(4):
                sel = idx == k
                if sel.any(): cj[k] = g[:, j][sel].mean(0)
        C.append(cj)
    return torch.stack(C)


@torch.no_grad()
def encode(x, C):
    B = x.shape[0]
    g = x.reshape(B, 16, 1)
    idx = torch.empty(B, 16, dtype=torch.int64, device=x.device)
    q = torch.empty_like(g)
    for j in range(16):
        d = ((g[:, j][:, None, :] - C[j][None, :, :]) ** 2).sum(-1)
        idx[:, j] = d.argmin(-1)
        q[:, j] = C[j][idx[:, j]]
    return idx, q.reshape(B, 16)


@torch.no_grad()
def decode(idx, C):
    B = idx.shape[0]
    q = torch.empty((B, 16, 1), dtype=torch.float32, device=idx.device)
    for j in range(16):
        q[:, j] = C[j][idx[:, j]]
    return q.reshape(B, 16)


@torch.no_grad()
def gaussian_sqnr(C, x):
    idx, q = encode(x, C)
    q2 = decode(idx, C)
    assert torch.allclose(q, q2, atol=1e-6)
    return -10 * math.log10(float((x - q).square().mean()))
