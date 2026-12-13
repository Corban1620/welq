"""WELQ 2.0: 30-generation real-weight pass (feedback + 16D LS projection)."""
from __future__ import annotations
import json, math, random, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from welq2 import BW16, quantize as bw_quant, decode as bw_decode
from cslq import quantize as CQ
from methods import harness as B3

BW = BW16()


def quantize_case(case, cfg, nblocks=None):
    x, su, sv, _ = CQ.regularize(case.W)
    Hs = CQ.rotate_hessian(case.H, su)
    Hs += torch.eye(case.k) * 0.025 * Hs.diag().mean()
    L = CQ.block_ldl(Hs, 16)
    P = cfg["P"].to(x.device); scale = cfg["scale"]
    q = torch.zeros_like(x)
    total = case.k // 16
    start = (total - nblocks) if nblocks else 0
    for i0 in range(total - 1, start - 1, -1):
        rows = x[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < total:
            err = x[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = rows + cfg["fb"] * (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err)
        flat = rows.reshape(16, case.n // 16, 16).permute(1, 0, 2).reshape(-1, 16)
        _, qq = bw_quant(flat, BW, scale=scale, P=P)
        q[i0 * 16:(i0 + 1) * 16] = qq.reshape(case.n // 16, 16, 16).permute(1, 0, 2).reshape(16, case.n)
    qs = q[start * 16:]
    sus = su[start * 16:]
    Wq = CQ.preapply_had(CQ.preapply_had(qs, 0), 1) * sus * sv
    return Wq


def fitness(case, cfg, nblocks=8):
    Wq = quantize_case(case, cfg, nblocks)
    W = case.W[case.k - nblocks * 16:]
    H = case.H[case.k - nblocks * 16:, case.k - nblocks * 16:]
    hp = CQ.h_weighted_error(Wq - W, H) / max(CQ.h_weighted_error(W, H), 1e-12)
    return -10 * math.log10(max(hp, 1e-30))


def main():
    case = B3.load_case("L0")
    torch.manual_seed(0)
    cfg = dict(fb=1.25, scale=1.0, P=torch.eye(16) * 1.0)
    best = (-1e9, None)
    log = []
    t0 = time.time()
    for gen in range(30):
        cfg["fb"] = round(random.uniform(1.15, 1.45), 3)
        cfg["scale"] = round(random.uniform(0.8, 1.3), 3)
        try:
            sq = fitness(case, cfg, nblocks=8)
        except Exception as ex:
            log.append(dict(gen=gen, status=str(ex))); print("gen",gen,"ERR",repr(ex),flush=True); continue
        # LS projection update on regularised rows
        xr, _, _, _ = CQ.regularize(case.W[:2048])
        flat = xr[:16].reshape(-1, 16)
        z, _ = bw_quant(flat, BW, scale=cfg["scale"])
        feat = bw_decode(z, BW, scale=cfg["scale"])
        M = feat.T @ feat + 1e-2 * torch.eye(16)
        cfg["P"] = torch.linalg.solve(M, feat.T @ flat)
        if sq > best[0]: best = (sq, dict(cfg)); best[1]["P"] = cfg["P"].clone()
        log.append(dict(gen=gen, sqnr=round(sq, 4), fb=cfg["fb"], scale=cfg["scale"]))
        print(f"gen {gen:02d} proxy {sq:7.3f} best {best[0]:7.3f} fb {cfg['fb']}", flush=True)
    if best[1] is None:
        print("NO VALID CONFIG", log[:3], flush=True); return
    out = dict(best_proxy=best[0], best_fb=best[1]["fb"], best_scale=best[1]["scale"], log=log)
    for tag in ("L0", "L10"):
        c = B3.load_case(tag)
        Wq = quantize_case(c, best[1])
        _, su, sv, _ = CQ.regularize(c.W)
        Wq, _, _ = B3.refit(c, Wq, su, sv)
        sc = B3.score(c, Wq); out[tag] = sc
        print(tag, round(sc["h_sqnr_db"], 3), round(sc["kl_proxy"], 6), flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    B3.save_json("results/welq2.json", out)


if __name__ == "__main__": main()
