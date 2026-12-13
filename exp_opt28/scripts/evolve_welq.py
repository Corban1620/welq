"""Focused 30-generation WELQ 1.0 real-weight optimisation."""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from welq import train_subgrids, encode as wen, decode as wde, wave_scan, wave_diff
from cslq import quantize as CQ
from methods import harness as B3


@torch.no_grad()
def encode_diffuse(x, Cs, alpha, lanes=32):
    B, d = x.shape
    idx = torch.empty((B, 4), dtype=torch.int64, device=x.device)
    rec = torch.empty_like(x)
    carry = torch.zeros(d, device=x.device)
    for s in range(0, B, lanes):
        sl = slice(s, min(s + lanes, B))
        ii, qq = wen(x[sl] - alpha * carry[None, :], Cs)
        idx[sl] = ii
        rec[sl] = qq + alpha * carry[None, :]
        carry = rec[sl].mean(0)
    return idx, rec


@torch.no_grad()
def decode_diffuse(idx, Cs, alpha, lanes=32):
    B, d = idx.shape[0], Cs.shape[-1]
    rec = torch.empty((B, d), dtype=torch.float32, device=idx.device)
    carry = torch.zeros(d, device=idx.device)
    for s in range(0, B, lanes):
        sl = slice(s, min(s + lanes, B))
        qq = wde(idx[sl], Cs) + alpha * carry[None, :]
        rec[sl] = qq
        carry = qq.mean(0)
    return rec


def quantize_case(case, cfg, Cs, nblocks=None):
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
        flat = rows.reshape(16, case.n // 16, 16).permute(1, 0, 2).reshape(-1, 16)
        idx, qq = encode_diffuse(flat, Cs, cfg["alpha"])
        q[i0 * 16:(i0 + 1) * 16] = qq.reshape(case.n // 16, 16, 16).permute(1, 0, 2).reshape(16, case.n)
    qs = q[start * 16:]; sus = su[start * 16:]
    return CQ.preapply_had(CQ.preapply_had(qs, 0), 1) * sus * sv


def fitness(case, cfg, Cs, nblocks=8):
    Wq = quantize_case(case, cfg, Cs, nblocks)
    W = case.W[case.k - nblocks * 16:]
    H = case.H[case.k - nblocks * 16:, case.k - nblocks * 16:]
    hp = CQ.h_weighted_error(Wq - W, H) / max(CQ.h_weighted_error(W, H), 1e-12)
    return -10 * math.log10(max(hp, 1e-30))


def lloyd_update(xr, Cs):
    flat = xr[:32].reshape(-1, 16)[:20000]
    for g in range(4):
        v = flat[:, g * 4:(g + 1) * 4]
        dist = ((v[:, None, :] - Cs[g][None, :, :]) ** 2).sum(-1)
        idx = dist.argmin(-1)
        for k in range(256):
            sel = idx == k
            if sel.any(): Cs[g, k] = v[sel].mean(0)
    return Cs


def main():
    case = B3.load_case("L0")
    xr, _, _, _ = CQ.regularize(case.W[:2048])
    Cs = train_subgrids(xr[:32].reshape(-1, 16)[:20000], steps=30)
    best = (-1e9, None, None); log = []; t0 = time.time()
    for gen in range(30):
        fb = 1.0 + 0.5 * gen / 29
        alpha = 0.05 + 0.25 * (gen % 10) / 9
        cfg = dict(fb=round(fb, 4), alpha=round(alpha, 4))
        try:
            sq = fitness(case, cfg, Cs, 8)
        except Exception as ex:
            log.append(dict(gen=gen, status=str(ex))); print("gen",gen,"ERR",repr(ex),flush=True); continue
        Cs = lloyd_update(xr, Cs)
        if sq > best[0]: best = (sq, dict(cfg), Cs.clone())
        log.append(dict(gen=gen, sqnr=round(sq, 4), fb=cfg["fb"], alpha=cfg["alpha"]))
        print(f"gen {gen:02d} proxy {sq:7.3f} best {best[0]:7.3f} fb {fb:.3f} alpha {alpha:.3f}", flush=True)
    if best[1] is None: print("NO VALID CONFIG", flush=True); return
    out = dict(best_proxy=best[0], best_cfg=best[1], log=log)
    for tag in ("L0", "L10"):
        c = B3.load_case(tag)
        Wq = quantize_case(c, best[1], best[2])
        _, su, sv, _ = CQ.regularize(c.W)
        Wq, _, _ = B3.refit(c, Wq, su, sv)
        sc = B3.score(c, Wq); out[tag] = sc
        print(tag, round(sc["h_sqnr_db"], 3), round(sc["kl_proxy"], 6), flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    B3.save_json("results/welq_opt.json", out)


if __name__ == "__main__": main()
