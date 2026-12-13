"""SSMQ on exact L0/L10 harness: train SSM coefficients on regularised weights."""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from ssmq import SSMQ, quant4
from methods import harness as B3
from cslq import quantize as CQ


def quantize_case(case, cfg):
    xr, su, sv, _ = CQ.regularize(case.W)
    Hq = CQ.rotate_hessian(case.H, su)
    Hq += torch.eye(case.k) * 0.025 * Hq.diag().mean()
    L = CQ.block_ldl(Hq, 16)
    m = SSMQ(cfg["d_state"], seed=cfg["seed"])
    # train on the regularised rows; sensitivity enters through row weighting
    tr = xr[:16] * case.sens[:16, None].sqrt()
    m.fit(tr, rounds=cfg["rounds"])
    q = torch.zeros_like(xr)
    for i0 in range(case.k // 16 - 1, -1, -1):
        rows = xr[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < case.k // 16:
            err = xr[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = rows + cfg.get("fb", 1.0) * (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err)
        _, qq = m.encode(rows.contiguous())
        q[i0 * 16:(i0 + 1) * 16] = qq
    return CQ.preapply_had(CQ.preapply_had(q, 0), 1) * su * sv


def main():
    out = {}; t0 = time.time()
    for tag, fb, rounds in [("L0", 1.0, 8), ("L10", 1.0, 8), ("L0", 1.2, 12)]:
        case = B3.load_case(tag)
        Wq = quantize_case(case, dict(d_state=8, seed=0, fb=fb, rounds=rounds))
        xr, su, sv, _ = CQ.regularize(case.W)
        Wq, _, _ = B3.refit(case, Wq, su, sv)
        sc = B3.score(case, Wq)
        key = f"{tag}_{fb}"
        out[key] = sc
        print(key, round(sc["h_sqnr_db"], 3), round(sc["kl_proxy"], 6),
              round(time.time() - t0, 1), flush=True)
    B3.save_json("results/ssmq.json", out)


if __name__ == "__main__": main()
