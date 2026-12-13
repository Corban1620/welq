"""Fast 4-D sub-lattice engine for full-model adaptive imprint.

256-entry fp16 4-D table = 8 bits / 4 weights = 2.00 bpw (2 KB).
8-bit residual table (256 x 4) -> 2.50 bpw; 64-entry table -> 1.50 bpw.
Same fb=1.4483 / alpha=0.2167 / block-LDLQ / refit as the 8-D engine, but the
nearest-neighbour search is 256-way instead of 65,536-way (~100x cheaper).
"""
from __future__ import annotations
import math, torch
from cslq import quantize as CQ
from convert_welq_adaptive import regularize_gpu

FB, ALPHA = 1.4483, 0.2167


@torch.no_grad()
def train_table(x, K=256, steps=30, T0=0.6, seed=0):
    torch.manual_seed(seed)
    C = x[torch.randperm(x.shape[0])[:K]].clone().float()
    for t in range(steps):
        T = T0 * math.exp(-3.5 * t / steps)
        d = (x[:, None, :] - C[None]).square().sum(-1)
        soft = torch.softmax(-d / max(T, 1e-4), -1)
        C = (soft.T @ x) / soft.sum(0).clamp_min(1e-6)[:, None]
    return C.half()


@torch.no_grad()
def nearest(x, C, chunk=16384):
    idx = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
    Cf = C.float()
    for s in range(0, x.shape[0], chunk):
        xb = x[s:s + chunk]
        d = xb.square().sum(-1)[:, None] - 2 * xb @ Cf.T + Cf.square().sum(-1)[None, :]
        idx[s:s + chunk] = d.argmin(-1)
    return idx


@torch.no_grad()
def encode_groups(x, Cb, Cr=None, alpha=ALPHA, lanes=4096):
    B = x.shape[0]
    rec = torch.empty_like(x)
    carry = torch.zeros(4, device=x.device)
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
def refit_gpu(weight, weight_q, H, su, sv, rounds=2, chunk=4096, damping=0.025):
    dev = weight_q.device
    Wq = weight_q.float().clone(); k, n = Wq.shape
    su = su.float().view(k, 1).clone(); sv = sv.float().view(1, n).clone()
    H = H.float()
    if damping > 0:
        H_err = H.clone(); H_err.diagonal().sub_(damping * H.diagonal().mean())
    else:
        H_err = H
    for _ in range(rounds):
        num = torch.zeros(n, device=dev); den = torch.zeros(n, device=dev)
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            wc, qc = weight[:, a:b].float(), Wq[:, a:b]
            num[a:b] = (qc * (H @ wc)).sum(0)
            den[a:b] = (qc * (H @ qc)).sum(0)
        c = torch.where(den > 1e-30, num / den.clamp_min(1e-30), torch.ones_like(num))
        Wq *= c.view(1, n); sv *= c.view(1, n)
        A = (Wq @ Wq.T) * H
        A.diagonal().add_(1e-6 * A.diagonal().mean())
        b_vec = torch.zeros(k, device=dev)
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            b_vec += (Wq[:, a:b] * (H @ weight[:, a:b].float())).sum(1)
        r = torch.linalg.solve(A, b_vec)
        r = torch.where(torch.isfinite(r) & (r > 0), r, torch.ones_like(r))
        Wq *= r.view(k, 1); su *= r.view(k, 1)
    return Wq, su, sv


@torch.no_grad()
def quantize_weight(W, H, Cb, Cr=None, fb=FB, alpha=ALPHA, device="cuda"):
    dev = torch.device(device)
    Wf = torch.nan_to_num(W.float().to(dev))
    Hf = torch.nan_to_num(H.float().to(dev), nan=0.0, posinf=1e6, neginf=-1e6)
    x, su, sv = regularize_gpu(Wf)
    Hs = CQ.rotate_hessian(Hf, su)
    Hs = (Hs + Hs.T) / 2
    base = max(float(Hs.diag().mean()), 1e-2)
    L = None
    for mult in (0.025, 0.1, 0.5, 2.0, 10.0, 100.0, 1000.0):
        try:
            L = CQ.block_ldl(Hs + torch.eye(Hs.shape[0], device=dev) * (mult * base), 16)
            break
        except Exception:
            continue
    if L is None:
        Hs = torch.diag(Hs.diagonal().clamp_min(base))
        L = CQ.block_ldl(Hs, 16)
    x = x.to(dev); Cg = Cb.to(dev); Cgr = Cr.to(dev) if Cr is not None else None
    q = torch.zeros_like(x)
    k, n = x.shape
    for i0 in range(k // 16 - 1, -1, -1):
        rows = x[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < k // 16:
            err = x[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = rows + fb * (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T.to(dev) @ err)
        flat = rows.reshape(16, n // 4, 4).permute(1, 0, 2).reshape(-1, 4)
        qq = encode_groups(flat, Cg, Cgr, alpha=alpha)
        q[i0 * 16:(i0 + 1) * 16] = qq.reshape(n // 4, 16, 4).permute(1, 0, 2).reshape(16, n)
    x = CQ.preapply_had(CQ.preapply_had(q, 0), 1) * su * sv.to(dev)
    Hd = Hf + torch.eye(Hf.shape[0], device=dev) * 0.025 * Hf.diag().mean()
    x, _, _ = refit_gpu(Wf, x, Hd, su.view(k, 1), sv.view(1, n).to(dev), damping=0.025)
    return x.cpu()
