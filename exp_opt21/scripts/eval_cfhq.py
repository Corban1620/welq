"""CFHQ on exact L0/L10 harness: Clifford-Fourier tiles + LDLQ + refit."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from cfhq import quantize_tiles, clifford_basis
from cslq import quantize as CQ
from methods import harness as B3


def quantize_case(case, fb=1.0, iters=12):
    x, su, sv, _ = CQ.regularize(case.W)
    Hs = CQ.rotate_hessian(case.H, su)
    Hs += torch.eye(case.k) * 0.025 * Hs.diag().mean()
    L = CQ.block_ldl(Hs, 32)
    Hm = clifford_basis(32).to(x.device)
    q = torch.zeros_like(x)
    for i0 in range(case.k // 32 - 1, -1, -1):
        rows = x[i0 * 32:(i0 + 1) * 32]
        if i0 + 1 < case.k // 32:
            err = x[(i0 + 1) * 32:] - q[(i0 + 1) * 32:]
            rows = rows + fb * (L[(i0 + 1) * 32:, i0 * 32:(i0 + 1) * 32].T @ err)
        tiles = rows.reshape(32, case.n // 32, 32).permute(1, 0, 2).contiguous()
        hdiag = Hs[i0 * 32:(i0 + 1) * 32].diag().clamp_min(1e-8).sqrt()
        w = hdiag[None, :].expand(case.n // 32, -1).unsqueeze(-1).expand(-1, -1, 32)
        _, qt = quantize_tiles(tiles, w=w, iters=iters, Hm=Hm)
        q[i0 * 32:(i0 + 1) * 32] = qt.reshape(case.n // 32, 32, 32).permute(1, 0, 2).reshape(32, case.n)
    return CQ.preapply_had(CQ.preapply_had(q, 0), 1) * su * sv


def main():
    out = {}; t0 = time.time()
    for tag, fb in [("L0", 1.0), ("L10", 1.0), ("L0", 1.2)]:
        case = B3.load_case(tag)
        Wq = quantize_case(case, fb)
        _, su, sv, _ = CQ.regularize(case.W)
        Wq, _, _ = B3.refit(case, Wq, su, sv)
        sc = B3.score(case, Wq)
        key = f"{tag}_{fb}"; out[key] = sc
        print(key, round(sc["h_sqnr_db"], 3), round(sc["kl_proxy"], 6),
              round(time.time() - t0, 1), flush=True)
    B3.save_json("results/cfhq.json", out)


if __name__ == "__main__": main()
