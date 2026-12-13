"""STQ on the exact L0/L10 harness: anneal the grid with H + global-KL energy."""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from stq_product import anneal_product, encode_product
from methods import harness as B3
from cslq import quantize as CQ


def train_grid(xr, Hq, s_all, cfg):
    """xr (k,n) regularised; Hq (k,k) rotated Hessian; s_all (k,) sensitivity."""
    sample = xr[:32].reshape(-1, 8)[:20000]
    # per 4-dim subgroup energy: average Hessian 4x4 block by input index mod 4
    groups = []
    for g in range(2):
        idx = torch.arange(4) + 4 * g
        H4 = Hq[idx][:, idx]
        s4 = s_all[idx]
        groups.append(anneal_product(sample, H=H4, s=s4, steps=cfg["steps"],
                                     T0=cfg["T0"], schedule=cfg["schedule"],
                                     seed=cfg["seed"] + g)[g])
    return groups


def quantize_case(case, cfg):
    xr, su, sv, _ = CQ.regularize(case.W)
    Hq = CQ.rotate_hessian(case.H, su)
    Hq += torch.eye(case.k) * 0.025 * Hq.diag().mean()
    # global KL target mapped into regularised basis (diagonal proxy)
    s = case.sens.float()
    L = CQ.block_ldl(Hq, 16)
    Cs = train_grid(xr, Hq, s, cfg)
    q = torch.zeros_like(xr)
    for i0 in range(case.k // 16 - 1, -1, -1):
        rows = xr[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < case.k // 16:
            err = xr[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = rows + cfg.get("fb", 1.0) * (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err)
        flat = rows.T.reshape(-1, 8)
        _, qq = encode_product(flat, Cs)
        q[i0 * 16:(i0 + 1) * 16] = qq.reshape(case.n, 16).T
    return CQ.preapply_had(CQ.preapply_had(q, 0), 1) * su * sv


def main():
    out = {}
    t0 = time.time()
    for tag, steps, T0, sch, fb in [("L0", 24, 0.5, "exp", 1.0),
                                    ("L10", 24, 0.5, "exp", 1.0),
                                    ("L0", 40, 0.3, "exp", 1.15)]:
        case = B3.load_case(tag)
        cfg = dict(steps=steps, T0=T0, schedule=sch, fb=fb, seed=0)
        Wq = quantize_case(case, cfg)
        xr, su, sv, _ = CQ.regularize(case.W)
        Wq, _, _ = B3.refit(case, Wq, su, sv)
        sc = B3.score(case, Wq)
        key = tag + f"_{steps}_{fb}"
        out[key] = sc
        print(key, round(sc["h_sqnr_db"], 3), round(sc["kl_proxy"], 6),
              round(time.time() - t0, 1), flush=True)
    B3.save_json("results/stq.json", out)


if __name__ == "__main__": main()
