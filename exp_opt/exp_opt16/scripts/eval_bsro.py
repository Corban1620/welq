"""BSRO on exact L0/L10 harness: base+sparse overlay with LDLQ and refit."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from bsro import encode, decode_from_index
from cslq import quantize as CQ
from methods import harness as B3


def quantize_case(case, fb=1.0, mag_scale=1.2):
    x, su, sv, _ = CQ.regularize(case.W)
    Hs = CQ.rotate_hessian(case.H, su)
    Hs += torch.eye(case.k) * 0.025 * Hs.diag().mean()
    L = CQ.block_ldl(Hs, 16)
    q = torch.zeros_like(x); n = case.n
    for i0 in range(case.k // 16 - 1, -1, -1):
        rows = x[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < case.k // 16:
            err = x[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = rows + fb * (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err)
        tiles = rows.reshape(16, n // 16, 16).permute(1, 0, 2).reshape(n // 16, 256)
        flat = tiles.reshape(n // 16, 16, 16).reshape(-1, 16)
        qq, ov, bi = encode(flat, mag_scale=mag_scale)
        chk = decode_from_index(bi, ov, mag_scale=mag_scale, device=flat.device)
        assert torch.allclose(qq, chk, atol=1e-6), "packed decode mismatch"
        qt = qq.reshape(n // 16, 16, 16)
        q[i0 * 16:(i0 + 1) * 16] = qt.reshape(n // 16, 16, 16).permute(1, 0, 2).reshape(16, n)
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
    B3.save_json("results/bsro.json", out)


if __name__ == "__main__": main()
