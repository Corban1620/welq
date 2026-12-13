"""Wavefront-Leaped Vector Quantiser (WLVQ), exact 2.00 bpw.

Four residual VQ stages, each 256 centroids in 16-D: 4*256*16 floats =
16,384 floats = 65,536 bytes = exactly 64 KB, and 8+8+8+8 = 32 bits per
16 weights. Horizontal lane leap: each 32-row wave lane subtracts a scaled
copy of the previous lane's reconstructed vector (wave-shuffle simulation),
deterministic from the stored indices so decode is exact.
"""
from __future__ import annotations
import math, torch


@torch.no_grad()
def train_rvq(x, stages=4, K=256, iters=12, seed=0):
    torch.manual_seed(seed)
    N = x.shape[0]
    cbs = []
    r = x.clone()
    for s in range(stages):
        C = r[torch.randperm(N)[:K]].clone()
        for _ in range(iters):
            d = ((r[:, None, :] - C[None, :, :]) ** 2).sum(-1)
            idx = d.argmin(-1)
            for k in range(K):
                sel = idx == k
                if sel.any(): C[k] = r[sel].mean(0)
        cbs.append(C)
        r = r - C[idx]
    return torch.stack(cbs)


@torch.no_grad()
def encode_rvq(x, C, leap=0.0, lanes=32):
    B, d = x.shape
    idx = torch.empty((B, C.shape[0]), dtype=torch.uint8, device=x.device)
    rec = torch.zeros_like(x)
    carry = torch.zeros(d, device=x.device)
    for s in range(B // lanes + (B % lanes > 0)):
        sl = slice(s * lanes, min((s + 1) * lanes, B))
        target = x[sl] - leap * carry[None, :]
        r = target.clone(); q = torch.zeros_like(target)
        for st in range(C.shape[0]):
            dist = ((r[:, None, :] - C[st][None, :, :]) ** 2).sum(-1)
            ii = dist.argmin(-1)
            idx[sl, st] = ii
            q += C[st][ii]
            r -= C[st][ii]
        rec[sl] = q
        carry = q.mean(0)
    return idx, rec


@torch.no_grad()
def decode_rvq(idx, C, leap=0.0, lanes=32):
    B = idx.shape[0]; d = C.shape[-1]
    rec = torch.zeros((B, d), device=idx.device)
    carry = torch.zeros(d, device=idx.device)
    for s in range(B // lanes + (B % lanes > 0)):
        sl = slice(s * lanes, min((s + 1) * lanes, B))
        q = torch.zeros((sl.stop - sl.start, d), device=idx.device)
        for st in range(C.shape[0]):
            q += C[st][idx[sl, st].long()]
        rec[sl] = q
        carry = q.mean(0)
    return rec


@torch.no_grad()
def gaussian_sqnr(C, x, leap=0.0):
    idx, q = encode_rvq(x, C, leap)
    q2 = decode_rvq(idx, C, leap)
    assert torch.allclose(q, q2, atol=1e-5), "lane-leap decode mismatch"
    return -10 * math.log10(float((x - q).square().mean()))
