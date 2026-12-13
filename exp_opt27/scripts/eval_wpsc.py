"""WPSC on exact L0/L10 harness: Haar DWT + non-uniform bits + LDLQ + refit."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from wpsc import encode, decode, bits_per_block
from cslq import quantize as CQ
from methods import harness as B3


def quantize_case(case, alloc, fb=1.0):
    x, su, sv, _ = CQ.regularize(case.W)
    Hs = CQ.rotate_hessian(case.H, su)
    Hs += torch.eye(case.k) * 0.025 * Hs.diag().mean()
    L = CQ.block_ldl(Hs, 128)
    q = torch.zeros_like(x)
    for i0 in range(case.k // 128 - 1, -1, -1):
        rows = x[i0 * 128:(i0 + 1) * 128]
        if i0 + 1 < case.k // 128:
            err = x[(i0 + 1) * 128:] - q[(i0 + 1) * 128:]
            rows = rows + fb * (L[(i0 + 1) * 128:, i0 * 128:(i0 + 1) * 128].T @ err)
        seq = rows.T.contiguous()
        idx, qq = encode(seq, alloc=alloc)
        q[i0 * 128:(i0 + 1) * 128] = qq.T
    return CQ.preapply_had(CQ.preapply_had(q, 0), 1) * su * sv


def main():
    out = {}; t0 = time.time()
    for tag, alloc, fb in [("L0", (2,2,2), 1.0), ("L10", (2,2,2), 1.0),
                           ("L0", (4,2,1), 1.0), ("L0", (2,2,2), 1.2)]:
        assert bits_per_block(alloc) == 256
        case = B3.load_case(tag)
        Wq = quantize_case(case, alloc, fb)
        _, su, sv, _ = CQ.regularize(case.W)
        Wq, _, _ = B3.refit(case, Wq, su, sv)
        sc = B3.score(case, Wq)
        key = f"{tag}_{alloc}_{fb}"; out[key] = sc
        print(key, round(sc["h_sqnr_db"], 3), round(sc["kl_proxy"], 6),
              round(time.time() - t0, 1), flush=True)
    B3.save_json("results/wpsc.json", out)


if __name__ == "__main__": main()
