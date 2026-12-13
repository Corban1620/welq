"""Global-Hessian Block Coordinate Descent (GH-BCD).

Works in the transposed regularised domain Y = X^T (out, in) with the rotated
Hessian Hs (in, in).  R = (Q - Y) Hs is maintained exactly and updated
incrementally.  For each 8-column block b (batched over all output rows):
  G_b = R_b - E_b H_bb ;  T_b = Y_b - G_b (H_bb + lam I)^{-1}
candidates are the Top-K Euclidean E8 vectors to T_b, re-ranked by the exact
local H_bb Mahalanobis distance.  No Cholesky, no LDL carry, no clipping.
"""
from __future__ import annotations
import math, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt38/scripts"),
          str(ROOT.parent / "exp_opt35/scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
import sanitize8 as S8
from cslq import quantize as CQ
from convert_welq_adaptive import regularize_gpu
from welq4_engine import refit_gpu

DEV = "cuda:0"


@torch.no_grad()
def topk_search(x, C, search, K, chunk=4096):
    Cth, cnh = search
    idx = torch.empty(x.shape[0], K, dtype=torch.int64, device=x.device)
    for s0 in range(0, x.shape[0], chunk):
        xb = x[s0:s0 + chunk].half()
        sc = torch.mm(xb, Cth) - cnh[None, :]
        idx[s0:s0 + chunk] = sc.topk(K, dim=1).indices
    return idx


@torch.no_grad()
def quantize_ghbcd(Wt, H, C, sweeps=4, order="alt", K=8, lam_frac=1e-3, dev=DEV, log=None):
    Wf = Wt.float().to(dev); Hf = H.float().to(dev)
    Hf = (Hf + Hf.T) / 2
    x, su, sv = regularize_gpu(Wf)
    Hs = CQ.rotate_hessian(Hf, su)
    Hs = (Hs + Hs.T) / 2
    Y = x.T.contiguous()                                   # (out, in)
    out, inn = Y.shape
    srch = S8.make_search(C)
    # init: plain nearest along input groups
    Q = torch.empty_like(Y)
    for b in range(0, inn, 8):
        ii = S8.nearest8(Y[:, b:b + 8], C, srch)
        Q[:, b:b + 8] = C[ii].float()
    R = (Q - Y) @ Hs
    lam = lam_frac * float(Hs.diag().mean())
    blocks = []
    for b in range(0, inn, 8):
        Hbb = Hs[b:b + 8, b:b + 8] + lam * torch.eye(8, device=dev)
        blocks.append(torch.linalg.inv(Hbb))
    for sw in range(sweeps):
        if order == "alt" and sw % 2 == 1:
            brange = range(inn - 8, -1, -8)
        else:
            brange = range(0, inn, 8)
        for b in brange:
            Eb = Q[:, b:b + 8] - Y[:, b:b + 8]
            Hbb = Hs[b:b + 8, b:b + 8]
            Gb = R[:, b:b + 8] - Eb @ Hbb
            Tb = Y[:, b:b + 8] - Gb @ blocks[b // 8]
            idx = topk_search(Tb, C, srch, K)
            cand = C[idx].float()                          # (out,K,8)
            d = cand - Tb.unsqueeze(1)
            score = torch.einsum('nki,ij,nkj->nk', d, Hbb, d)
            kb = score.argmin(1)
            Qnew = cand.gather(1, kb.view(-1, 1, 1).expand(-1, 1, 8)).squeeze(1)
            delta = Qnew - Q[:, b:b + 8]
            R += delta @ Hs[b:b + 8, :]
            Q[:, b:b + 8] = Qnew
        if log is not None:
            E = Q - Y
            hp = float((E * (E @ Hs)).sum() / (Y * (Y @ Hs)).sum())
            log.append(dict(sweep=sw, h_proxy=hp, sqnr_db=round(-10 * math.log10(max(hp, 1e-30)), 3)))
    q = Q.T.contiguous()                                   # back to (in,out) regularised
    xq = CQ.preapply_had(CQ.preapply_had(q, 0), 1) * su * sv.to(dev)
    Hd = Hf + torch.eye(Wf.shape[0], device=dev) * 0.025 * Hf.diag().mean()
    xq, _, _ = refit_gpu(Wf, xq, Hd, su.view(Wf.shape[0], 1), sv.view(1, Wf.shape[1]).to(dev), damping=0.025)
    return xq.cpu()
