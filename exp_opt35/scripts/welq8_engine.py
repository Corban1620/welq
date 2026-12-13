"""WELQ-8D-Gosset quantiser for a single (W, H) -- reusable imprint engine.

Locked mechanics inherited from exp_opt29/exp_opt34:
  1 MB fp16 Gosset E8 codebook; 24-step Lloyd refinement; 16-bit index / 8 weights
  (2.00 bpw), optional 4-bit residual stage (2.50 bpw); fb = 1.4483; alpha = 0.2167;
  block-LDL feedback, free fp16 scale refit.  Returns W_q in the original basis.
"""
from __future__ import annotations
import math
import torch
from cslq import quantize as CQ

FB, ALPHA = 1.4483, 0.2167


@torch.no_grad()
def nearest(x, C, chunk=4096):
    idx = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
    Cf = C.float()
    for s in range(0, x.shape[0], chunk):
        xb = x[s:s + chunk]
        d = xb.square().sum(-1)[:, None] - 2 * xb @ Cf.T + Cf.square().sum(-1)[None, :]
        idx[s:s + chunk] = d.argmin(-1)
    return idx


@torch.no_grad()
def lloyd(C, x, steps=24, chunk=4096):
    C = C.float(); x = x.float()
    for _ in range(steps):
        num = torch.zeros_like(C); den = torch.zeros(len(C), device=C.device)
        for s in range(0, x.shape[0], chunk):
            xb = x[s:s + chunk]
            ii = nearest(xb, C)
            num.index_add_(0, ii, xb)
            den.index_add_(0, ii, torch.ones(len(ii), device=C.device))
        live = den > 0
        C = torch.where(live[:, None], num / den.clamp_min(1)[:, None], C)
    return C.half()


@torch.no_grad()
def encode_groups(x, Cb, Cr=None, alpha=ALPHA, lanes=32):
    B = x.shape[0]
    rec = torch.empty_like(x)
    carry = torch.zeros(8, device=x.device)
    for s in range(0, B, lanes):
        sl = slice(s, min(s + lanes, B))
        tgt = x[sl] - alpha * carry[None, :]
        ii = nearest(tgt, Cb)
        q = Cb[ii].float() + alpha * carry[None, :]
        if Cr is not None:
            jj = nearest(tgt - q, Cr)
            q = q + Cr[jj].float()
        rec[sl] = q
        carry = q.mean(0)
    return rec


@torch.no_grad()
def quantize_weight(W, H, Cb, Cr=None, fb=FB, alpha=ALPHA, device="cuda"):
    """W: (k,n) float CPU; H: (k,k) float CPU.  Returns W_q float CPU."""
    dev = torch.device(device)
    Wf = W.float(); Hf = H.float()
    x, su, sv, _ = CQ.regularize(Wf)
    Hs = CQ.rotate_hessian(Hf, su)
    Hs = Hs + torch.eye(Hs.shape[0]) * 0.025 * Hs.diag().mean()
    L = CQ.block_ldl(Hs, 16)
    x = x.to(dev); Cg = Cb.to(dev)
    Cg_r = Cr.to(dev) if Cr is not None else None
    q = torch.zeros_like(x)
    k, n = x.shape
    for i0 in range(k // 16 - 1, -1, -1):
        rows = x[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < k // 16:
            err = x[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = rows + fb * (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T.to(dev) @ err)
        flat = rows.reshape(16, n // 8, 8).permute(1, 0, 2).reshape(-1, 8)
        qq = encode_groups(flat, Cg, Cg_r, alpha=alpha)
        q[i0 * 16:(i0 + 1) * 16] = qq.reshape(n // 8, 16, 8).permute(1, 0, 2).reshape(16, n)
    x = CQ.preapply_had(CQ.preapply_had(q.cpu(), 0), 1) * su * sv
    Hd = Hf + torch.eye(Hf.shape[0]) * 0.025 * Hf.diag().mean()
    x, _, _ = CQ.refit_scales(Wf, x, Hd, su.view(k, 1), sv.view(1, n), damping=0.025)
    return x
