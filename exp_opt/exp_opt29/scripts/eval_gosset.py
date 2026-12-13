"""WELQ-8D-Gosset: E8-initialised 1 MB codebook + locked fb/alpha + Lloyd."""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from e8_init import e8_codebook
from welq8 import nearest, encode_diffuse
from cslq import quantize as CQ
from methods import harness as B3

FB, ALPHA, SCALE = 1.4483, 0.2167, 0.9


def llioyd_refine(x, C, steps=24, chunk=4096):
    N = x.shape[0]
    Cf = C.float()
    for it in range(steps):
        num = torch.zeros_like(Cf); den = torch.zeros(65536, device=C.device)
        for s in range(0, N, chunk):
            xb = x[s:s + chunk]
            # cross-lane diffusion context from previous lane reconstructed mean
            idx = nearest(xb, C)
            num.index_add_(0, idx.long(), xb)
            den.index_add_(0, idx.long(), torch.ones(len(idx), device=C.device))
        live = den > 0
        C = torch.where(live[:, None], (num / den.clamp_min(1)[:, None]), C.float()).half()
    return C


def quantize_case(case, C, fb=FB, alpha=ALPHA):
    x, su, sv, _ = CQ.regularize(case.W)
    Hs = CQ.rotate_hessian(case.H, su)
    Hs += torch.eye(case.k) * 0.025 * Hs.diag().mean()
    L = CQ.block_ldl(Hs, 16)
    q = torch.zeros_like(x)
    for i0 in range(case.k // 16 - 1, -1, -1):
        rows = x[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < case.k // 16:
            err = x[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = rows + fb * (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err)
        flat = rows.reshape(16, case.n // 8, 8).permute(1, 0, 2).reshape(-1, 8).to(C.device)
        idx, qq = encode_diffuse(flat, C, alpha)
        q[i0 * 16:(i0 + 1) * 16] = qq.cpu().reshape(case.n // 8, 16, 8).permute(1, 0, 2).reshape(16, case.n)
    return CQ.preapply_had(CQ.preapply_had(q, 0), 1) * su * sv


def main():
    dev = "cuda"; t0 = time.time(); out = {}
    C0, _ = e8_codebook()
    C0 = (C0 * SCALE).half().to(dev)
    for tag in ("L0", "L10"):
        case = B3.load_case(tag)
        x, _, _, _ = CQ.regularize(case.W)
        sample = x[:384].reshape(-1, 8)[:200000].to(dev)
        C = llioyd_refine(sample, C0 if tag == "L0" else C, steps=24)
        print(tag, "refined", round(time.time() - t0, 1), flush=True)
        Wq = quantize_case(case, C).cpu()
        _, su, sv, _ = CQ.regularize(case.W)
        Wq, _, _ = B3.refit(case, Wq, su, sv)
        sc = B3.score(case, Wq); out[tag] = sc
        print(tag, round(sc["h_sqnr_db"], 3), round(sc["kl_proxy"], 6),
              round(time.time() - t0, 1), flush=True)
    B3.save_json("results/welq_gosset.json", out)


if __name__ == "__main__": main()
