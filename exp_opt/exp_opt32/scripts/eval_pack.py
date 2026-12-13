"""WELQ-Pack 30-generation real-weight pass + full validation."""
from __future__ import annotations
import json, math, random, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from pack2d import encode_2d, decode_2d
from cslq import quantize as CQ
from methods import harness as B3

CK = torch.load(str(ROOT.parent / "exp_opt29/work/e8_checkpoint.pt"), map_location="cpu", weights_only=False)
C = CK["codebook"]


def quantize_case(case, fb, nblocks=None):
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
            rows = torch.nan_to_num(rows + fb * (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err)).clamp(-50, 50)
        rp = rows.reshape(8, 2, case.n // 4, 4).permute(0, 2, 1, 3).reshape(-1, 8)
        idx, qq = encode_2d(rp, Cg, fb=fb)
        q[i0 * 16:(i0 + 1) * 16] = qq.reshape(8, case.n // 4, 2, 4).permute(0, 2, 1, 3).reshape(16, case.n)
    qs = q[start * 16:]; sus = su[start * 16:]
    return CQ.preapply_had(CQ.preapply_had(qs, 0), 1) * sus * sv


def fitness(case, fb, nblocks=8):
    Wq = quantize_case(case, fb, nblocks)
    W = case.W[case.k - nblocks * 16:]
    H = case.H[case.k - nblocks * 16:, case.k - nblocks * 16:]
    hp = CQ.h_weighted_error(Wq - W, H) / max(CQ.h_weighted_error(W, H), 1e-12)
    return -10 * math.log10(max(hp, 1e-30))


def main():
    case = B3.load_case("L0"); t0 = time.time(); best = (-1e9, None); log = []
    for gen in range(30):
        fb = round(1.10 + 0.16 * gen / 29, 4)
        try: sq = fitness(case, fb, 8)
        except Exception as ex:
            log.append(dict(gen=gen, status=str(ex))); print("gen",gen,"ERR",repr(ex),flush=True); continue
        if not math.isfinite(sq):
            log.append(dict(gen=gen, status="non-finite", fb=fb)); continue
        if sq > best[0]: best = (sq, fb)
        log.append(dict(gen=gen, sqnr=round(sq, 4), fb=fb))
        print(f"gen {gen:02d} proxy {sq:7.3f} best {best[0]:7.3f} fb {fb}", flush=True)
    if best[1] is None: print("NO VALID CONFIG", flush=True); return
    out = dict(best_proxy=best[0], best_fb=best[1], log=log, table_bytes=C.numel()*2)
    for tag in ("L0", "L10"):
        c = B3.load_case(tag)
        Wq = quantize_case(c, best[1])
        _, su, sv, _ = CQ.regularize(c.W)
        Wq, _, _ = B3.refit(c, Wq, su, sv)
        sc = B3.score(c, Wq); out[tag] = sc
        print(tag, round(sc["h_sqnr_db"], 3), round(sc["kl_proxy"], 6), flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    B3.save_json("results/pack.json", out)


if __name__ == "__main__": main()
