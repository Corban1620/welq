"""WELQ-8D: 65,536-entry fp16 8-D codebook = exactly 1 MB. 16-bit index per 8 weights."""
from __future__ import annotations
import math, torch


@torch.no_grad()
def train_codebook(x, steps=12, T0=0.5, seed=0, chunk=512):
    torch.manual_seed(seed)
    N = x.shape[0]
    C = x[torch.randperm(N)[:65536]].clone().half().float()
    for it in range(steps):
        T = T0 * math.exp(-3.0 * it / steps)
        num = torch.zeros_like(C); den = torch.zeros(65536, device=x.device)
        for s in range(0, N, chunk):
            xb = x[s:s + chunk]
            d = xb.square().sum(-1)[:, None] - 2 * xb @ C.T + C.square().sum(-1)[None, :]
            idx = d.argmin(-1)
            num.index_add_(0, idx, xb.float())
            den.index_add_(0, idx, torch.ones(len(idx), device=x.device))
        live = den > 0
        C = torch.where(live[:, None], num / den.clamp_min(1)[:, None], C)
    return C.half()


@torch.no_grad()
def nearest(x, C, chunk=4096):
    idx = torch.empty(x.shape[0], dtype=torch.uint16, device=x.device)
    Cf = C.float()
    for s in range(0, x.shape[0], chunk):
        xb = x[s:s + chunk]
        d = xb.square().sum(-1)[:, None] - 2 * xb.float() @ Cf.T + Cf.square().sum(-1)[None, :]
        idx[s:s + chunk] = d.argmin(-1).to(torch.uint16)
    return idx


@torch.no_grad()
def encode_diffuse(x, C, alpha, lanes=32):
    B = x.shape[0]
    idx = torch.empty((B,), dtype=torch.uint16, device=x.device)
    rec = torch.empty_like(x)
    carry = torch.zeros(8, device=x.device)
    for s in range(0, B, lanes):
        sl = slice(s, min(s + lanes, B))
        ii = nearest(x[sl] - alpha * carry[None, :], C)
        idx[sl] = ii
        qq = C[ii.long()].float() + alpha * carry[None, :]
        rec[sl] = qq
        carry = qq.mean(0)
    return idx, rec


@torch.no_grad()
def decode(idx, C, alpha=0.0, lanes=32):
    B = idx.shape[0]
    rec = torch.empty((B, 8), dtype=torch.float32, device=idx.device)
    carry = torch.zeros(8, device=idx.device)
    for s in range(0, B, lanes):
        sl = slice(s, min(s + lanes, B))
        qq = C[idx[sl].long()].float() + alpha * carry[None, :]
        rec[sl] = qq
        carry = qq.mean(0)
    return rec
