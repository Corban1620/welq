"""30-generation optimisation of the dynamic rotor WELQ-8D engine."""
from __future__ import annotations
import json, math, random, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3"), str(ROOT.parent / "exp_opt29/scripts")):
    if p not in sys.path: sys.path.insert(0, p)
from phase import encode, decode
from cslq import quantize as CQ
from methods import harness as B3

CKPT = torch.load(str(ROOT / "work/e8_checkpoint.pt"), map_location="cpu", weights_only=False)
C = CKPT["codebook"]


def quantize_case(case, cfg, nblocks=None):
    x, su, sv, _ = CQ.regularize(case.W)
    Hs = CQ.rotate_hessian(case.H, su)
    Hs += torch.eye(case.k) * 0.025 * Hs.diag().mean()
    L = CQ.block_ldl(Hs, 16)
    q = torch.zeros_like(x); total = case.k // 16
    start = (total - nblocks) if nblocks else 0
    Cg = C.to(x.device)
    for i0 in range(total - 1, start - 1, -1):
        rows = x[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < total:
            err = x[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = rows + cfg["fb"] * (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err)
        flat = rows.reshape(16, case.n // 8, 8).permute(1, 0, 2).reshape(-1, 8)
        idx, qq = encode(flat, Cg, fb=cfg["fb"], a=cfg["a"], b=cfg["b"])
        q[i0 * 16:(i0 + 1) * 16] = qq.reshape(case.n // 8, 16, 8).permute(1, 0, 2).reshape(16, case.n)
    qs = q[start * 16:]; sus = su[start * 16:]
    return CQ.preapply_had(CQ.preapply_had(qs, 0), 1) * sus * sv


def fitness(case, cfg, nblocks=8):
    Wq = quantize_case(case, cfg, nblocks)
    W = case.W[case.k - nblocks * 16:]
    H = case.H[case.k - nblocks * 16:, case.k - nblocks * 16:]
    hp = CQ.h_weighted_error(Wq - W, H) / max(CQ.h_weighted_error(W, H), 1e-12)
    return -10 * math.log10(max(hp, 1e-30))


def main():
    case = B3.load_case("L0"); t0 = time.time()
    best = (-1e9, None); log = []
    for gen in range(30):
        cfg = dict(fb=round(random.uniform(1.0, 1.5), 4), a=round(random.uniform(0.05, 0.8), 4),
                   b=torch.randn(8) * random.uniform(0.0, 0.2))
        try: sq = fitness(case, cfg, 8)
        except Exception as ex:
            log.append(dict(gen=gen, status=str(ex))); print("gen",gen,"ERR",repr(ex),flush=True); continue
        if sq > best[0]: best = (sq, dict(cfg))
        log.append(dict(gen=gen, sqnr=round(sq, 4), fb=cfg["fb"], a=cfg["a"]))
        print(f"gen {gen:02d} proxy {sq:7.3f} best {best[0]:7.3f} fb {cfg['fb']} a {cfg['a']}", flush=True)
    if best[1] is None: print("NO VALID CONFIG", flush=True); return
    out = dict(best_proxy=best[0], best_cfg={k: (v.tolist() if isinstance(v, torch.Tensor) else v) for k, v in best[1].items()}, log=log)
    for tag in ("L0", "L10"):
        c = B3.load_case(tag)
        Wq = quantize_case(c, best[1])
        _, su, sv, _ = CQ.regularize(c.W)
        Wq, _, _ = B3.refit(c, Wq, su, sv)
        sc = B3.score(c, Wq); out[tag] = sc
        print(tag, round(sc["h_sqnr_db"], 3), round(sc["kl_proxy"], 6), flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    B3.save_json("results/phase.json", out)


if __name__ == "__main__": main()
