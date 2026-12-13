"""WELQ-8D-Phase: dynamic Householder rotor driven by horizontal lane carry."""
from __future__ import annotations
import torch


@torch.no_grad()
def nearest(x, C, chunk=4096):
    idx = torch.empty(x.shape[0], dtype=torch.uint16, device=x.device)
    Cf = C.float()
    for s in range(0, x.shape[0], chunk):
        xb = x[s:s + chunk]
        d = xb.square().sum(-1)[:, None] - 2 * xb.float() @ Cf.T + Cf.square().sum(-1)[None, :]
        idx[s:s + chunk] = d.argmin(-1).to(torch.uint16)
    return idx


def rotor(carry, a, b):
    """Inline double-Householder-style operator from the incoming lane vector."""
    u = a * carry + b
    u = u / u.norm().clamp_min(1e-6)
    H = torch.eye(len(u), device=u.device) - 2 * torch.outer(u, u)
    return H


@torch.no_grad()
def encode(x, C, fb=1.0, a=0.5, b=None, lanes=32):
    B, d = x.shape
    if b is None: b = torch.zeros(d, device=x.device)
    idx = torch.empty(B, dtype=torch.uint16, device=x.device)
    rec = torch.empty_like(x)
    carry = torch.zeros(d, device=x.device)
    for s in range(0, B, lanes):
        sl = slice(s, min(s + lanes, B))
        H = rotor(carry, a, b)
        target = (x[sl] - fb * carry[None, :]) @ H.T       # inverse twist (H symmetric orthogonal)
        ii = nearest(target, C)
        idx[sl] = ii
        qq = C[ii.long()].float() @ H.T + fb * carry[None, :]
        rec[sl] = qq
        carry = qq.mean(0)
    return idx, rec


@torch.no_grad()
def decode(idx, C, fb=1.0, a=0.5, b=None, lanes=32):
    B = idx.shape[0]; d = C.shape[-1]
    if b is None: b = torch.zeros(d, device=idx.device)
    rec = torch.empty((B, d), dtype=torch.float32, device=idx.device)
    carry = torch.zeros(d, device=idx.device)
    for s in range(0, B, lanes):
        sl = slice(s, min(s + lanes, B))
        H = rotor(carry, a, b)
        qq = C[idx[sl].long()].float() @ H.T + fb * carry[None, :]
        rec[sl] = qq
        carry = qq.mean(0)
    return rec
