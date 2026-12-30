"""Summarize exp160 probe_dflash160.jsonl into compact tables for diagnosis/README."""
from __future__ import annotations
import os, json, sys, collections, statistics
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path

p = Path(sys.argv[1] if len(sys.argv) > 1 else '/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt160/results/probe_dflash160.jsonl')
rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
rows = [r for r in rows if r.get('kind') == 'probe_dflash160']
by = collections.defaultdict(list)
for r in rows:
    by[(r['tier'], r['seed_label'], r['temperature'])].append(r)


def f(v, n=1):
    return '—' if v is None else f'{v:.{n}f}'


for tier in sorted({r['tier'] for r in rows}):
    print(f'\n===== tier {tier} =====')
    for sl in ['greedy', 'seed42', 'seed43', 'seed44', 'canonical']:
        rs = [r for r in rows if r['tier'] == tier and r['seed_label'] == sl]
        if not rs:
            continue
        overall = [r for r in rs if r['domain'] in ('Coding', 'Code-Edit', 'Tools/JSON', 'Math', 'Chat/Prose')]
        ce = [r for r in rs if r['domain'] == 'Code-Edit']
        print(f'-- {sl}: prompts={len(rs)} '
              f'Overall_mean_tok={statistics.mean(r["tok_s_req"] for r in overall):.1f} '
              f'Overall_mean_tau={statistics.mean(r["mean_tau"] for r in overall):.3f} '
              f'CodeEdit_tok={f(ce[0]["tok_s_req"] if ce else None)} '
              f'CodeEdit_tau={f(ce[0]["mean_tau"] if ce else None,3)} '
              f'prob_unload={sum(1 for r in rs if r["probation_unload_fired"])}/{len(rs)} '
              f'dynT1max={max(r["dyn_t1_gib_max"] for r in rs):.3f} '
              f'T1hit={statistics.mean(r["t1_expert_hit_pct"] for r in rs):.1f}%')
        for r in rs:
            print(f'   {r["domain"]:13s} tok={r["tok_s_req"]:6.1f} tau={r["mean_tau"]:5.2f} '
                  f'M={r["M_counts"]} m2d_tau={f(r["m2_dflash_mean_tau"],2)} '
                  f'm4L_tau={f(r["m4_lookup_mean_tau"],2)}({r["m4_lookup_n"]}) '
                  f'm8L_tau={f(r["m8_lookup_mean_tau"],2)}({r["m8_lookup_n"]}) '
                  f'lkTrig={r["lookup_trigger_rate"]:.2f} zAcc={r["lookup_zero_accept_rate"]:.2f}({r["lookup_burst_n"]}) '
                  f'unload={r["probation_unload_fired"]}@{r["probation_unload_step"]} '
                  f'dyn={r["dyn_t1_gib_max"]:.2f} T1={r["t1_expert_hit_pct"]:.0f}% '
                  f'T2B/s={r["t2_bytes_step_mean"]/1e6:.0f}MB '
                  f'byM={ {k: (round(v["step_ms"],1), round(v["verify_ms"],1), round(v["draft_ms"],1), v["n"]) for k,v in r["timing_by_M"].items()} }')
        for r in rs:
            if tier == '2.50' and r['domain'] == 'Code-Edit':
                print(f'   CE prefix [{sl}]: {r["output_prefix150"]!r}')
