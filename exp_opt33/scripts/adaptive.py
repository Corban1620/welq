"""Dynamic non-uniform bit allocator on the verified WELQ-8D-Gosset engine.

1.5 bpw = 12-bit / 8 weights (4,096-entry fp16 table = 64 KB).
2.5 bpw = 16-bit E8 base (1 MB) + 4-bit residual (16-entry table).
3.0 bpw would need 24 bits; implemented as 16-bit base + 8-bit residual
(256-entry table, +4 KB) but not used under the 2.00 bpw average cap.
"""
from __future__ import annotations
import math, torch


@torch.no_grad()
def nearest(x, C, chunk=4096):
    idx = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
    Cf = C.float()
    for s in range(0, x.shape[0], chunk):
        xb = x[s:s + chunk]
        d = xb.square().sum(-1)[:, None] - 2 * xb.float() @ Cf.T + Cf.square().sum(-1)[None, :]
        idx[s:s + chunk] = d.argmin(-1)
    return idx


@torch.no_grad()
def train_table(x, K, steps=10, seed=0):
    torch.manual_seed(seed)
    N = x.shape[0]
    C = x[torch.randperm(N)[:K]].clone().float()
    for _ in range(steps):
        idx = nearest(x, C)
        num = torch.zeros_like(C); den = torch.zeros(K, device=x.device)
        num.index_add_(0, idx, x); den.index_add_(0, idx, torch.ones(len(idx), device=x.device))
        live = den > 0
        C = torch.where(live[:, None], num / den.clamp_min(1)[:, None], C)
    return C.half()


@torch.no_grad()
def quantize_flat(x, Cbase, Cres=None, lanes=32, fb=0.0, alpha=0.0):
    B = x.shape[0]
    idx = torch.empty(B, dtype=torch.int64, device=x.device)
    rec = torch.empty_like(x)
    carry = torch.zeros(8, device=x.device)
    for s in range(0, B, lanes):
        sl = slice(s, min(s + lanes, B))
        tgt = x[sl] - alpha * carry[None, :]
        ii = nearest(tgt, Cbase)
        q = Cbase[ii].float() + alpha * carry[None, :]
        if Cres is not None:
            r = tgt - q
            jj = nearest(r, Cres)
            q = q + Cres[jj].float()
        idx[sl] = ii
        rec[sl] = q
        carry = q.mean(0)
    return idx, rec
