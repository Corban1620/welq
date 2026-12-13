"""Target validation: L0 q_proj at full 2.50 bpw (un-sacrificed).

20 bits per 8 weights = 16-bit Gosset E8 base + 4-bit residual stage.
Locked: fb=1.4483, alpha=0.2167; 24-step Lloyd refinement on real weights.
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from cslq import quantize as CQ
from methods import harness as B3

FB, ALPHA = 1.4483, 0.2167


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
def quantize_groups(x, Cb, Cr, alpha=ALPHA, lanes=32):
    B = x.shape[0]
    rec = torch.empty_like(x)
    carry = torch.zeros(8, device=x.device)
    for s in range(0, B, lanes):
        sl = slice(s, min(s + lanes, B))
        tgt = x[sl] - alpha * carry[None, :]
        ib = nearest(tgt, Cb)
        q = Cb[ib].float() + alpha * carry[None, :]
        ir = nearest(tgt - q, Cr)
        q = q + Cr[ir].float()
        rec[sl] = q
        carry = q.mean(0)
    return rec


def quantize_case(case, Cb, Cr):
    x, su, sv, _ = CQ.regularize(case.W)
    Hs = CQ.rotate_hessian(case.H, su)
    Hs += torch.eye(case.k) * 0.025 * Hs.diag().mean()
    L = CQ.block_ldl(Hs, 16)
    q = torch.zeros_like(x)
    dev = Cb.device
    for i0 in range(case.k // 16 - 1, -1, -1):
        rows = x[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < case.k // 16:
            err = x[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = torch.nan_to_num(rows + FB * (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err)).clamp(-50, 50)
        flat = rows.reshape(16, case.n // 8, 8).permute(1, 0, 2).reshape(-1, 8).to(dev)
        qq = quantize_groups(flat, Cb, Cr)
        q[i0 * 16:(i0 + 1) * 16] = qq.cpu().reshape(case.n // 8, 16, 8).permute(1, 0, 2).reshape(16, case.n)
    return CQ.preapply_had(CQ.preapply_had(q, 0), 1) * su * sv


def lloyd(C, x, steps=24):
    C = C.float(); x = x.float()
    for _ in range(steps):
        idx = nearest(x, C)
        num = torch.zeros_like(C); den = torch.zeros(len(C), device=C.device)
        num.index_add_(0, idx, x); den.index_add_(0, idx, torch.ones(len(idx), device=C.device))
        live = den > 0
        C = torch.where(live[:, None], num / den.clamp_min(1)[:, None], C)
    return C


def main():
    dev = "cuda"; t0 = time.time()
    ck = torch.load(str(ROOT.parent / "exp_opt29/work/e8_checkpoint.pt"), map_location="cpu", weights_only=False)
    C = ck["codebook"].to(dev).float()
    case = B3.load_case("L0")
    x, _, _, _ = CQ.regularize(case.W)
    sample = x[:256].reshape(-1, 8)[:150000].to(dev)
    C = lloyd(C, sample, steps=24).half()
    print("base refined", round(time.time() - t0, 1), flush=True)
    qb = quantize_groups(sample[:20000], C, torch.zeros((1, 8), device=dev).half())
    res = sample[:20000] - qb
    Cr = lloyd(torch.randn(16, 8, device=dev).half() * 0.05, res, steps=10).half()
    print("residual trained", round(time.time() - t0, 1), flush=True)
    Wq = quantize_case(case, C, Cr).cpu()
    _, su, sv, _ = CQ.regularize(case.W)
    Wq, _, _ = B3.refit(case, Wq, su, sv)
    sc = B3.score(case, Wq)
    sc.update(dict(bits_per_weight=2.5, table_bytes=(C.numel()+Cr.numel())*2,
                   fb=FB, alpha=ALPHA, lloyd_steps=24))
    print("L0_2.5bpw", round(sc["h_sqnr_db"], 3), round(sc["kl_proxy"], 6), flush=True)
    B3.save_json("results/validate_l0.json", sc)
    print("elapsed", round(time.time()-t0,1), flush=True)


if __name__ == "__main__": main()
