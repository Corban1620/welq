"""Dual-grid product CAQ on the exact L0/L10 harness (Hadamard + LDLQ + refit)."""
from __future__ import annotations
import json, math, sys, time, itertools
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from dual import viterbi_grid, decode_grid, step
from methods import harness as B3
from cslq import quantize as CQ


def init_luts(cfg):
    s = torch.arange(256)
    v = ((s >> 0) & 1).float() * 2 + ((s >> 2) & 1).float() * 4
    return (v - 3) * cfg["ampA"], (v - 3) * cfg["ampB"]


def dual_encode_tiles(tiles, cfg, rounds=1):
    B, T = tiles.shape
    dev = tiles.device
    sa = torch.zeros(B, dtype=torch.int64, device=dev)
    sb = torch.zeros(B, dtype=torch.int64, device=dev)
    LA, LB = cfg["LUT_A"].to(dev), cfg["LUT_B"].to(dev)
    ya = yb = None
    for _ in range(rounds):
        ba, ya, sa = viterbi_grid(tiles if yb is None else tiles - yb, LA, cfg["rules_A"], sa)
        bb, yb, sb = viterbi_grid(tiles - ya, LB, cfg["rules_B"], sb)
    return ya + yb


def quantize_rows(rows, cfg):
    k, n = rows.shape
    tiles = rows.reshape(16, n // 16, 16).permute(1, 2, 0).reshape(n // 16, 256)
    q = dual_encode_tiles(tiles, cfg, cfg.get("rounds", 1))
    return q.reshape(n // 16, 16, 16).permute(2, 0, 1).reshape(k, n)


def quantize_case(case, cfg, nblocks=None):
    xr, su, sv, _ = CQ.regularize(case.W)
    Hs = CQ.rotate_hessian(case.H, su)
    Hs += torch.eye(case.k) * 0.025 * Hs.diag().mean()
    L = CQ.block_ldl(Hs, 16)
    q = torch.zeros_like(xr)
    total = case.k // 16
    start = (total - nblocks) if nblocks else 0
    for i0 in range(total - 1, start - 1, -1):
        rows = xr[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < total:
            err = xr[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = rows + cfg.get("fb", 1.0) * (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err)
        q[i0 * 16:(i0 + 1) * 16] = quantize_rows(rows.contiguous(), cfg)
    Wq = CQ.preapply_had(CQ.preapply_had(q[start * 16:], 0), 1) * su[start * 16:] * sv
    return Wq


def fitness(cfg, case, nblocks=8):
    Wq = quantize_case(case, cfg, nblocks)
    W = case.W[case.k - nblocks * 16:]
    H = case.H[case.k - nblocks * 16:, case.k - nblocks * 16:]
    hp = CQ.h_weighted_error(Wq - W, H) / max(CQ.h_weighted_error(W, H), 1e-12)
    return -10 * math.log10(max(hp, 1e-30))


def verify(case, cfg):
    xr, su, sv, _ = CQ.regularize(case.W)
    Wq = quantize_case(case, cfg)
    Wq, _, _ = B3.refit(case, Wq, su, sv)
    return B3.score(case, Wq)


def main():
    case = B3.load_case("L0")
    results = []
    t0 = time.time()
    for ra, rb, fb in itertools.product((30, 1, 90), (90, 110, 1), (1.1, 1.3, 1.5)):
        cfg = dict(rules_A=[ra, ra], rules_B=[rb, rb], fb=fb, rounds=1,
                   ampA=0.35, ampB=0.7)
        LA, LB = init_luts(cfg); cfg["LUT_A"], cfg["LUT_B"] = LA, LB
        try:
            sq = fitness(cfg, case, nblocks=8)
        except Exception as ex:
            print("skip", ra, rb, fb, ex, flush=True); continue
        results.append((sq, cfg))
        print(f"rules {ra}/{rb} fb {fb} proxy {sq:.3f}", flush=True)
    results.sort(key=lambda x: -x[0])
    best = results[0][1]
    print("BEST PROXY", results[0][0], best["rules_A"], best["rules_B"], best["fb"], flush=True)
    out = dict(best_proxy=results[0][0], cfg={k: (v.tolist() if isinstance(v, torch.Tensor) else v) for k, v in best.items()},
               tuning=[(round(s, 4), c["rules_A"], c["rules_B"], c["fb"]) for s, c in results])
    (ROOT / "results/tuning.json").write_text(json.dumps(out, indent=2))
    v0 = verify(B3.load_case("L0"), best)
    v1 = verify(B3.load_case("L10"), best)
    out["L0"], out["L10"] = v0, v1
    (ROOT / "results/final.json").write_text(json.dumps(out, indent=2))
    print("L0", round(v0["h_sqnr_db"], 3), "L10", round(v1["h_sqnr_db"], 3),
          "elapsed", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__": main()
