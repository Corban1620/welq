"""WLVQ 30-generation real-weight pass + full L0/L10 validation."""
from __future__ import annotations
import json, math, random, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from wlvq import train_rvq, encode_rvq, decode_rvq
from cslq import quantize as CQ
from methods import harness as B3


def quantize_case(case, cfg, nblocks=None, C=None):
    x, su, sv, _ = CQ.regularize(case.W)
    Hs = CQ.rotate_hessian(case.H, su)
    Hs += torch.eye(case.k) * 0.025 * Hs.diag().mean()
    L = CQ.block_ldl(Hs, 16)
    if C is None: C = cfg["C"]
    q = torch.zeros_like(x); total = case.k // 16
    start = (total - nblocks) if nblocks else 0
    for i0 in range(total - 1, start - 1, -1):
        rows = x[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < total:
            err = x[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = rows + cfg["fb"] * (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err)
        flat = rows.reshape(16, case.n // 16, 16).permute(1, 0, 2).reshape(-1, 16)
        idx, qq = encode_rvq(flat, C, leap=cfg.get("leap", 0.0))
        q[i0 * 16:(i0 + 1) * 16] = qq.reshape(case.n // 16, 16, 16).permute(1, 0, 2).reshape(16, case.n)
    qs = q[start * 16:]; sus = su[start * 16:]
    return CQ.preapply_had(CQ.preapply_had(qs, 0), 1) * sus * sv


def fitness(case, cfg, C, nblocks=8):
    Wq = quantize_case(case, cfg, nblocks, C)
    W = case.W[case.k - nblocks * 16:]
    H = case.H[case.k - nblocks * 16:, case.k - nblocks * 16:]
    hp = CQ.h_weighted_error(Wq - W, H) / max(CQ.h_weighted_error(W, H), 1e-12)
    return -10 * math.log10(max(hp, 1e-30))


def main():
    case = B3.load_case("L0")
    xr, _, _, _ = CQ.regularize(case.W[:2048])
    C0 = train_rvq(xr[:16].reshape(-1, 16).repeat(32, 1), stages=4, K=256, iters=3)
    cfg = dict(fb=1.0, leap=0.0, C=C0)
    best = (-1e9, None, None); log = []; t0 = time.time()
    for gen in range(30):
        cfg["fb"] = round(random.uniform(1.0, 1.5), 3)
        cfg["leap"] = round(random.uniform(0.0, 0.5), 3)
        try:
            sq = fitness(case, cfg, C0, 8)
        except Exception as ex:
            log.append(dict(gen=gen, status=str(ex))); print("gen",gen,"ERR",repr(ex),flush=True); continue
        # centroid least-squares refinement on a proxy residual
        flat = xr[:32].reshape(-1, 16)[:20000]
        idx, q = encode_rvq(flat, C0, 0.0)
        res = flat - q
        for st in range(4):
            j = idx[:, st].long()
            for k in range(256):
                sel = j == k
                if sel.any(): C0[st, k] += 0.05 * res[sel].mean(0)
        if sq > best[0]: best = (sq, dict(cfg), C0.clone())
        log.append(dict(gen=gen, sqnr=round(sq, 4), fb=cfg["fb"], leap=cfg["leap"]))
        print(f"gen {gen:02d} proxy {sq:7.3f} best {best[0]:7.3f} fb {cfg['fb']} leap {cfg['leap']}", flush=True)
    if best[1] is None:
        print("NO VALID CONFIG", flush=True); return
    out = dict(best_proxy=best[0], best_fb=best[1]["fb"], best_leap=best[1]["leap"], log=log)
    for tag in ("L0", "L10"):
        c = B3.load_case(tag)
        Wq = quantize_case(c, best[1], None, best[2])
        _, su, sv, _ = CQ.regularize(c.W)
        Wq, _, _ = B3.refit(c, Wq, su, sv)
        sc = B3.score(c, Wq); out[tag] = sc
        print(tag, round(sc["h_sqnr_db"], 3), round(sc["kl_proxy"], 6), flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    B3.save_json("results/wlvq.json", out)


if __name__ == "__main__": main()
