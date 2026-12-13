"""TGNQ: topologically routed permutation + closed-form E8P with block-LDLQ."""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from graph import affinity, prim_mst_order, nn_path_order, block_local_order
from cslq import e8p, quantize as CQ
from methods import harness as B3


@torch.no_grad()
def quantize_case(case, perm, fb=1.0, damping=0.025):
    Wp = case.W[perm]
    Hp = case.H[perm][:, perm]
    k, n = Wp.shape
    x, su, sv, _ = CQ.regularize(Wp)
    Hs = CQ.rotate_hessian(Hp, su)
    Hs = Hs + torch.eye(k) * damping * Hs.diag().mean()
    L = CQ.block_ldl(Hs, 16)
    q = torch.zeros_like(x)
    for i0 in range(k // 16 - 1, -1, -1):
        rows = x[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < k // 16:
            err = x[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = rows + fb * (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err)
        tiles = rows.reshape(16, n // 16, 16).permute(1, 0, 2).reshape(n // 16, 256)
        _, qt = e8p.encode(tiles.reshape(n // 16, 32, 8))
        q[i0 * 16:(i0 + 1) * 16] = qt.reshape(n // 16, 16, 16).permute(1, 0, 2).reshape(16, n)
    q = CQ.preapply_had(CQ.preapply_had(q, 0), 1) * su * sv
    Wq = torch.empty_like(q)
    Wq[perm] = q
    su_orig = torch.empty_like(su); su_orig[perm] = su
    return Wq, su_orig, sv


def main():
    out = {}; t0 = time.time()
    for tag in ("L0", "L10"):
        case = B3.load_case(tag)
        A = affinity(case.H)
        orders = {"nn": nn_path_order(A), "mst": prim_mst_order(A),
                  "block_nn": block_local_order(A, 128, "nn"),
                  "block_mst": block_local_order(A, 128, "mst"),
                  "identity": torch.arange(case.k)}
        for name, perm in orders.items():
            for fb in (1.0, 1.15):
                Wq, su, sv = quantize_case(case, perm, fb=fb)
                Wq, _, _ = B3.refit(case, Wq, su, sv)
                sc = B3.score(case, Wq)
                key = f"{tag}_{name}_{fb}"
                out[key] = sc
                print(key, round(sc["h_sqnr_db"], 3), round(sc["kl_proxy"], 6),
                      round(time.time() - t0, 1), flush=True)
    B3.save_json("results/tgnq.json", out)


if __name__ == "__main__": main()
