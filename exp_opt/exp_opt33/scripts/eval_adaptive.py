"""WELQ-Adaptive full-matrix validation on L0 and L10 with global allocation."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from adaptive import train_table, quantize_flat
from cslq import quantize as CQ
from methods import harness as B3

CK = torch.load(str(ROOT.parent / "exp_opt29/work/e8_checkpoint.pt"), map_location="cpu", weights_only=False)
BASE = CK["codebook"]


def quantize_case(case, Cbase, Cres=None, fb=1.4483):
    x, su, sv, _ = CQ.regularize(case.W)
    Hs = CQ.rotate_hessian(case.H, su)
    Hs += torch.eye(case.k) * 0.025 * Hs.diag().mean()
    L = CQ.block_ldl(Hs, 16)
    q = torch.zeros_like(x)
    dev = Cbase.device
    for i0 in range(case.k // 16 - 1, -1, -1):
        rows = x[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < case.k // 16:
            err = x[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = torch.nan_to_num(rows + fb * (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err)).clamp(-50, 50)
        flat = rows.reshape(16, case.n // 8, 8).permute(1, 0, 2).reshape(-1, 8).to(dev)
        _, qq = quantize_flat(flat, Cbase, Cres)
        q[i0 * 16:(i0 + 1) * 16] = qq.cpu().reshape(case.n // 8, 16, 8).permute(1, 0, 2).reshape(16, case.n)
    return CQ.preapply_had(CQ.preapply_had(q, 0), 1) * su * sv


def main():
    t0 = time.time(); dev = "cuda"
    cases = {tag: B3.load_case(tag) for tag in ("L0", "L10")}
    tr = {tag: float(c.H.trace()) for tag, c in cases.items()}
    order = sorted(tr, key=tr.get, reverse=True)
    sensitive, insensitive = order[0], order[1]
    print("Hessian traces", tr, "sensitive", sensitive, flush=True)
    out = dict(traces=tr, sensitive=sensitive, allocation={sensitive: 2.5, insensitive: 1.5})
    for tag in cases:
        x, _, _, _ = CQ.regularize(cases[tag].W)
        sample = x[:256].reshape(-1, 8)[:100000].to(dev)
        if tag == sensitive:
            Cb = BASE.to(dev)
            Cr = train_table(sample - Cb[__import__('torch').randperm(len(Cb))[:len(Cb)]*0], 16, steps=6) if False else train_table(torch.randn(10000,8,device=dev)*0.1, 16, steps=6)
            # actual residual stats from base quantisation
            _, qb = quantize_flat(sample[:20000], Cb)
            Cr = train_table(sample[:20000] - qb, 16, steps=6)
            bits = 20; tables = (65536*8 + 16*8)*2
        else:
            Cb = train_table(sample, 4096, steps=12)
            Cr = None; bits = 12; tables = 4096*8*2
        Wq = quantize_case(cases[tag], Cb, Cr).cpu()
        _, su, sv, _ = CQ.regularize(cases[tag].W)
        Wq, _, _ = B3.refit(cases[tag], Wq, su, sv)
        sc = B3.score(cases[tag], Wq)
        sc.update(dict(bits_per_weight=bits/8, table_bytes=tables))
        out[tag] = sc
        print(tag, round(sc['h_sqnr_db'],3), round(sc['kl_proxy'],6), bits/8, 'bpw', tables, 'bytes', flush=True)
    out['net_h_sqnr'] = sum(out[t]['h_sqnr_db'] for t in ('L0','L10'))/2
    out['avg_bpw'] = sum(out[t]['bits_per_weight'] for t in ('L0','L10'))/2
    out['elapsed_s'] = round(time.time()-t0,1)
    B3.save_json("results/adaptive.json", out)
    print("NET", round(out['net_h_sqnr'],3), 'avg bpw', out['avg_bpw'], flush=True)


if __name__ == "__main__": main()
