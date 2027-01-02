"""Quick correctness check: sampling.filtered_probs_rows + rejection helpers vs reference."""
from __future__ import annotations
import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
import torch
from welq.spec.sampling import (filtered_probs_rows, _exact_probs_1d,
                                pointmass_reject_pair, dflash_reject_pair)

@torch.no_grad()
def main():
    dev = 'cuda:0'
    torch.manual_seed(7)
    # 8 rows realistic logits, mixed scales
    rows = torch.randn(8, 262144, device=dev) * 2.5 - 1.0
    rows[3] *= 3.0
    ref = torch.stack([_exact_probs_1d(rows[i], 1.0, 0.95, 0, 0.005) for i in range(8)], 0)
    t0 = time.perf_counter()
    for _ in range(20):
        got = filtered_probs_rows(rows, 1.0, 0.95, 0, 0.005)
    torch.cuda.synchronize()
    t_fast = (time.perf_counter() - t0) / 20 * 1000
    t0 = time.perf_counter()
    for _ in range(5):
        ref2 = torch.stack([_exact_probs_1d(rows[i], 1.0, 0.95, 0, 0.005) for i in range(8)], 0)
    torch.cuda.synchronize()
    t_ref = (time.perf_counter() - t0) / 5 * 1000
    tv = 0.5 * (got - ref).abs().sum(dim=-1).max().item()
    mad = (got - ref).abs().max().item()
    print(f'[sampling fast] TV max {tv:.3e} max_abs {mad:.3e} fast_ms {t_fast:.2f} ref_ms {t_ref:.2f}', flush=True)
    # masked-row case (some -inf)
    rows2 = rows.clone()
    rows2[:, 5:] = float('-inf')
    rows2[:, 7] = 0.0
    ref2 = torch.stack([_exact_probs_1d(rows2[i], 1.0, 0.95, 0, 0.005) for i in range(8)], 0)
    got2 = filtered_probs_rows(rows2, 1.0, 0.95, 0, 0.005)
    tv2 = 0.5 * (got2 - ref2).abs().sum(dim=-1).max().item()
    print(f'[sampling fast] masked TV max {tv2:.3e}', flush=True)
    # pointmass rejection TV with K=3 drafts
    p = filtered_probs_rows(rows[:4], 1.0, 0.95, 0, 0.005)
    K = 3
    top = torch.topk(p[0], 5).indices[1:4].to(torch.long)
    g = torch.Generator(device=dev).manual_seed(11)
    n = 4000
    us = torch.rand(n, K + 1, device=dev, generator=g)
    outs = []
    for i in range(n):
        pair = pointmass_reject_pair(p, top, us[i])
        outs.append(pair)
    pv = torch.stack(outs)
    got_tok = torch.where(pv[:, 0] >= 1, top[0].expand(n), pv[:, 1])
    h = torch.bincount(got_tok, minlength=262144).float() / n
    tv_pm = 0.5 * (h - p[0]).abs().sum().item()
    print(f'[sampling fast] pointmass TV {tv_pm:.4f} (N={n})', flush=True)
    # dflash rejection TV with S=64 shortlist
    S = 64
    sl = torch.randperm(262144, device=dev)[:S].to(torch.long)
    ql = rows[:3, :S] * 1.5
    qp = torch.softmax(ql.float(), -1)
    loc = torch.stack([torch.multinomial(qp[j], n, replacement=True, generator=g) for j in range(3)], dim=1)
    outs = []
    for i in range(n):
        outs.append(dflash_reject_pair(p, ql, loc[i], sl, us[i]))
    pv = torch.stack(outs)
    draft0 = sl[loc[:, 0]]
    got_tok = torch.where(pv[:, 0] >= 1, draft0, pv[:, 1])
    h = torch.bincount(got_tok, minlength=262144).float() / n
    tv_df = 0.5 * (h - p[0]).abs().sum().item()
    print(f'[sampling fast] dflash TV {tv_df:.4f} (N={n})', flush=True)
    res = dict(tv_fast=tv, mad_fast=mad, tv_masked=tv2, tv_pointmass=tv_pm, tv_dflash=tv_df,
               fast_ms=round(t_fast, 3), ref_ms=round(t_ref, 3))
    (ROOT / 'exp_opt/exp_opt167/results/test_sampling_fast167.json').write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
