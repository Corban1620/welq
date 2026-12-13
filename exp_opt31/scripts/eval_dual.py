"""WELQ-Dual 30-generation real-weight pass + full L0/L10 validation."""
from __future__ import annotations
import json, math, random, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from dual import init_tables, encode, decode, lloyd
from cslq import quantize as CQ
from methods import harness as B3


def quantize_case(case, cfg, A, B, nblocks=None):
    x, su, sv, _ = CQ.regularize(case.W)
    Hs = CQ.rotate_hessian(case.H, su)
    Hs += torch.eye(case.k) * 0.025 * Hs.diag().mean()
    L = CQ.block_ldl(Hs, 16)
    q = torch.zeros_like(x); total = case.k // 16
    start = (total - nblocks) if nblocks else 0
    for i0 in range(total - 1, start - 1, -1):
        rows = x[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < total:
            err = x[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = rows + cfg["fb"] * (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err)
        flat = rows.reshape(16, case.n // 8, 8).permute(1, 0, 2).reshape(-1, 8)
        ia, ib, qq = encode(flat, A, B, iters=cfg["iters"])
        q[i0 * 16:(i0 + 1) * 16] = qq.reshape(case.n // 8, 16, 8).permute(1, 0, 2).reshape(16, case.n)
    qs = q[start * 16:]; sus = su[start * 16:]
    return CQ.preapply_had(CQ.preapply_had(qs, 0), 1) * sus * sv


def fitness(case, cfg, A, B, nblocks=8):
    Wq = quantize_case(case, cfg, A, B, nblocks)
    W = case.W[case.k - nblocks * 16:]
    H = case.H[case.k - nblocks * 16:, case.k - nblocks * 16:]
    hp = CQ.h_weighted_error(Wq - W, H) / max(CQ.h_weighted_error(W, H), 1e-12)
    return -10 * math.log10(max(hp, 1e-30))


def main():
    case = B3.load_case("L0")
    xr, _, _, _ = CQ.regularize(case.W[:2048])
    sample = xr[:32].reshape(-1, 8)[:50000]
    A, B = init_tables()
    best = (-1e9, None, None, None); log = []; t0 = time.time()
    for gen in range(30):
        cfg = dict(fb=1.4483, iters=random.choice((2, 3, 4, 5)))
        try: sq = fitness(case, cfg, A, B, 8)
        except Exception as ex:
            log.append(dict(gen=gen, status=str(ex))); print("gen",gen,"ERR",repr(ex),flush=True); continue
        A, B = lloyd(sample, A, B, rounds=1)
        if sq > best[0]: best = (sq, dict(cfg), A.clone(), B.clone())
        log.append(dict(gen=gen, sqnr=round(sq, 4), iters=cfg["iters"]))
        print(f"gen {gen:02d} proxy {sq:7.3f} best {best[0]:7.3f} iters {cfg['iters']}", flush=True)
    if best[1] is None: print("NO VALID CONFIG", flush=True); return
    out = dict(best_proxy=best[0], best_cfg=best[1], log=log,
               table_bytes=(A.numel()+B.numel())*2)
    for tag in ("L0", "L10"):
        c = B3.load_case(tag)
        Wq = quantize_case(c, best[1], best[2], best[3])
        _, su, sv, _ = CQ.regularize(c.W)
        Wq, _, _ = B3.refit(c, Wq, su, sv)
        sc = B3.score(c, Wq); out[tag] = sc
        print(tag, round(sc["h_sqnr_db"], 3), round(sc["kl_proxy"], 6), flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    B3.save_json("results/dual.json", out)


if __name__ == "__main__": main()
