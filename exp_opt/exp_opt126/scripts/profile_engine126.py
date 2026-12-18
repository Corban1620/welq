"""exp126 Step1: exact per-token CUDA kernel-node / family profile on the native engine.

Loads a checkpoint, captures the single hipGraphExec_t, prefills ``ctx`` tokens,
then profiles one graph replay under torch.profiler.  Writes one JSONL record with
the exact kernel node count, per-kernel count/time, top-10 families, and a
pre_step microbenchmark.
"""
from __future__ import annotations
import argparse, json, os, statistics, sys, time
from pathlib import Path
import torch
from torch.profiler import profile, ProfilerActivity

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
from welq.eval.qwen4_chat import load_qwen4_tokenizer

V125 = ROOT / 'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'
V121 = ROOT / 'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
TEXT = ("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: "
        "William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ") * 400


def fam(name: str) -> str:
    nm = name[5:] if name.startswith('void ') else name
    pats = [
        ('moe', ['moe_gateup', 'moe_down', 'moe_shared_epi', 'moe_reduce', 'router_topk']),
        ('dense_spine', ['dense_col256', 'dense_epilogue', 'dense_multi']),
        ('hc_norm_prewht', ['hc_', 'prewht', 'gemv_bf16', 'act_prewht', 'gate_prewht', 'rmsnorm']),
        ('gdn', ['gdn_', 'prewht_kernel']),
        ('qsa', ['qsa_', 'gemv_int8']),
        ('lmhead', ['lmhead', 'argmax']),
        ('ple_engram', ['ple_', 'engram']),
    ]
    for f, ps in pats:
        if any(nm.startswith(p) for p in ps):
            return f
    if nm.startswith('embed') or nm.startswith('step_end'):
        return 'embed_step'
    return 'other'


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', choices=['v125', 'v121'], default='v125')
    ap.add_argument('--ctx', type=int, default=128)
    ap.add_argument('--tag', default='before')
    ap.add_argument('--out', default=str(ROOT / 'exp_opt/exp_opt126/results/step1_profile126.jsonl'))
    args = ap.parse_args()
    ckpt = V125 if args.ckpt == 'v125' else V121
    tok = load_qwen4_tokenizer(BASE)
    ids = tok.encode(TEXT, add_special_tokens=False)
    print('tokens', len(ids), flush=True)
    t0 = time.time()
    eng = Qwen4Engine(ckpt, verbose=False)
    load_s = time.time() - t0
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    print('loaded', args.ckpt, round(load_s, 2), flush=True)
    prompt = ids[:args.ctx]
    eng.prefill_chunked(prompt, chunk_size=256)
    # Warm up decode after prefill
    for _ in range(8):
        cur = eng.get_argmax(); eng.run_token(cur, use_graph=True, sync=True)
    # pre_step timing on fresh state copy, no graph replay (CPU latency)
    eng.reset_state()
    pre_times = []
    for i in range(200):
        a = time.perf_counter(); eng.pre_step(1 + (i % 100)); b = time.perf_counter()
        pre_times.append((b - a) * 1e6)
    torch.cuda.synchronize()
    eng.reset_state()
    eng.prefill_chunked(prompt, chunk_size=256)
    for _ in range(8):
        cur = eng.get_argmax(); eng.run_token(cur, use_graph=True, sync=True)
    cur = int(eng.get_argmax()); eng.pre_step(cur)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        eng.graph.replay(); torch.cuda.synchronize()
    kernels = []
    total_us = 0.0; total_nodes = 0
    for ev in prof.key_averages():
        t = float(ev.self_device_time_total)
        c = int(ev.count)
        if t <= 0:
            continue
        nm = ev.key
        if not any(x in nm for x in ('kernel', 'Kernel')) and 'void ' not in nm:
            # keep everything with device time - these are HIP kernels
            pass
        kernels.append(dict(name=nm, family=fam(nm), count=c, total_us=round(t / c if c else t, 5),
                            total_us_all=round(t, 5), avg_us=round(t / c, 5) if c else 0.0))
        total_us += t; total_nodes += c
    kernels.sort(key=lambda x: x['total_us_all'], reverse=True)
    fam_tot = {}
    for k in kernels:
        d = fam_tot.setdefault(k['family'], {'count': 0, 'total_us': 0.0})
        d['count'] += k['count']; d['total_us'] += k['total_us_all']
    for d in fam_tot.values():
        d['total_us'] = round(d['total_us'], 5)
    # Node count for one token; profiler's key_averages count should equal number of node launches.
    rec = dict(kind='step1_profile126', phase=args.tag, ckpt=args.ckpt, ctx=args.ctx,
               load_s=round(load_s, 2), node_count=int(total_nodes),
               unique_kernels=len(kernels), sum_kernel_ms=round(total_us / 1000.0, 5),
               families=fam_tot,
               top10_families=sorted(fam_tot.items(), key=lambda kv: kv[1]['total_us'], reverse=True)[:10],
               top10_kernels=kernels[:10],
               kernels=kernels,
               pre_step_median_us=round(statistics.median(pre_times), 2),
               pre_step_mean_us=round(statistics.mean(pre_times), 2),
               pre_step_p90_us=round(sorted(pre_times)[int(0.9 * len(pre_times))], 2))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Replace prior record for same (phase, ckpt, ctx) to keep idempotent
    rows = []
    if out.exists():
        rows = [json.loads(l) for l in open(out) if l.strip()]
    rows = [r for r in rows if not (r.get('phase') == args.tag and r.get('ckpt') == args.ckpt and r.get('ctx') == args.ctx)]
    rows.append(rec)
    with open(out, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + '\n')
    print('PROFILE', args.tag, args.ckpt, 'nodes', total_nodes, 'sum_ms', rec['sum_kernel_ms'],
          'pre_med_us', rec['pre_step_median_us'], flush=True)
    print('TOP FAMILIES')
    for k, v in rec['top10_families']:
        print(f'  {k:18s} nodes={v["count"]:4d} total_ms={v["total_us"]/1000:8.4f}')
    print('TOP KERNELS')
    for k in kernels[:10]:
        print(f'  {k["total_us_all"]/1000:8.4f} ms n={k["count"]:3d} avg={k["avg_us"]:7.2f}us {k["name"]}')


if __name__ == '__main__':
    main()
