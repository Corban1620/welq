"""Microbenchmark fast candidate filter vs exact full-sort reference on 262K vocab."""
from __future__ import annotations
import os, json
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
import sys, time
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
import torch
from welq.spec.sampling import _exact_probs_1d, fast_filtered_probs

@torch.no_grad()
def main():
    dev = 'cuda:0'
    out = []
    for name, scale, V in (('peaked_s3', 3.0, 262144), ('moderate_s1', 1.0, 262144), ('flat_uniform', 0.0, 262144)):
        torch.manual_seed(123)
        lg = torch.randn(V, device=dev) * scale - 1.5
        p_ref = _exact_probs_1d(lg, 1.0, 0.95, 0, 0.005)
        p_new = fast_filtered_probs(lg, 1.0, 0.95, 0, 0.005)
        mad = float((p_ref - p_new).abs().max().item())
        g1 = torch.Generator(device=dev).manual_seed(99)
        g2 = torch.Generator(device=dev).manual_seed(99)
        same = 0
        for _ in range(200):
            a = int(torch.multinomial(p_ref, 1, generator=g1).item())
            b = int(torch.multinomial(p_new, 1, generator=g2).item())
            same += int(a == b)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(300):
            p = _exact_probs_1d(lg, 1.0, 0.95, 0, 0.005)
            t = torch.multinomial(p, 1)
        torch.cuda.synchronize(); dt_ref = (time.perf_counter() - t0) / 300 * 1000
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(300):
            p = fast_filtered_probs(lg, 1.0, 0.95, 0, 0.005)
            t = torch.multinomial(p, 1)
        torch.cuda.synchronize(); dt_new = (time.perf_counter() - t0) / 300 * 1000
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(300):
            p = fast_filtered_probs(lg, 1.0, 0.95, 0, 0.005, check_ties=False)
        torch.cuda.synchronize(); dt_new_ns = (time.perf_counter() - t0) / 300 * 1000
        rec = dict(shape='1xV', case=name, max_abs_diff=mad, draws_equal_200=same,
                   ref_total_ms=round(dt_ref, 4), new_total_ms=round(dt_new, 4),
                   new_syncfree_filter_ms=round(dt_new_ns, 4))
        out.append(rec); print(rec, flush=True)
    # 2D [8, V] batched (M=8 verify rows) reference loop vs fast batched
    lg8 = torch.randn(8, V, device=dev) * 2.0 - 1.0
    pr8 = torch.stack([_exact_probs_1d(lg8[i], 1.0, 0.95, 0, 0.005) for i in range(8)], 0)
    pn8 = fast_filtered_probs(lg8, 1.0, 0.95, 0, 0.005)
    mad8 = float((pr8 - pn8).abs().max().item())
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(200):
        pr = torch.stack([_exact_probs_1d(lg8[i], 1.0, 0.95, 0, 0.005) for i in range(8)], 0)
    torch.cuda.synchronize(); d8r = (time.perf_counter() - t0) / 200 * 1000
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(200):
        pn = fast_filtered_probs(lg8, 1.0, 0.95, 0, 0.005)
    torch.cuda.synchronize(); d8n = (time.perf_counter() - t0) / 200 * 1000
    rec8 = dict(shape='8xV', case='moderate_s2', max_abs_diff=mad8,
                ref_rows_filter_ms=round(d8r, 4), new_batched_filter_ms=round(d8n, 4))
    out.append(rec8); print(rec8, flush=True)
    with open(ROOT / 'exp_opt/exp_opt167/results/bench_fast_filter167.json', 'w') as f:
        json.dump(out, f, indent=2)

if __name__ == '__main__':
    main()
