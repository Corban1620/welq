"""exp151 Step 1b: true-MSE global Lagrangian rate allocation under exact Honkware H4 ceilings.

Spine/shared (116 matrices): choose between H-aware INT8 LDLQ+BCD (8.0 bpw) and
cell-balanced WELQ Col128 4.0 bpw. Routed experts (5,888 matrices): smooth native
rates {1.5,1.75,2.0,2.25,2.5,2.75,3.0,3.5} bpw (no 1.0 collapse, no 4.0 bimodal bloat).
Exact byte model includes packed payload + fp16 su/sv + fp32 Delta; global lambda
minimizes sum S_i * noise(r_i) with exact ceilings and greedy residual fill <=2MB.
"""
from __future__ import annotations
import os, sys, json, time, math, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt151/scripts')]
import numpy as np
import common151 as C

# Relative MSE (weight-domain) noise curve, measured/tracked from exp141 probes
# and smooth interpolation/extrapolation: int8 LDLQ+BCD ~8.5e-5 (use 1.0e-4),
# Col128 4.0 ~7e-3; expert rates measured at 2.25/2.5/2.75/3.0/3.5.
NOISE = {1.5: 0.220, 1.75: 0.150, 2.0: 0.098, 2.25: 0.0689,
         2.5: 0.0499, 2.75: 0.0333, 3.0: 0.0245, 3.5: 0.0120}
SPINE_OPTIONS = [
    dict(kind='int8', rate=8.0, noise=0.00010),
    dict(kind='col128', rate=4.0, noise=0.0070),
]


def options_for(row):
    if row['group'] == 'spine':
        M, N = int(row['M']), int(row['N'])
        nm = str(row['name'])
        opts = [dict(kind=o['kind'], rate=o['rate'], noise=o['noise'],
                     bytes=C.matrix_bytes(o['kind'], M, N, o['rate'])) for o in SPINE_OPTIONS]
        if not nm.startswith('shared_'):
            # Spine-smart rule: Mamba-2 in/out projections and all attention projections
            # stay H-aware INT8 LDLQ+BCD; lower-sensitivity shared experts may use Col128 4.0.
            opts = [o for o in opts if o['kind'] == 'int8']
        return opts
    M, N = int(row['M']), int(row['N'])
    return [dict(kind='welq', rate=float(r), noise=float(NOISE[r]),
                 bytes=C.expert_bytes(r, M, N)) for r in C.EXPERT_RATES]


def allocate(tier: str, rows: list[dict], budget: int):
    items = []
    for r in rows:
        S = float(r.get('true_mse', 0.0))
        if not (S > 0 and math.isfinite(S)):
            S = max(1e-30, float(r.get('exact_out_energy', 0.0)))
        opts = options_for(r)
        items.append(dict(row=r, S=S, opts=opts))
    total_budget = int(budget) - C.FIXED_LAYERS
    # binary search lambda over log scale
    def choose(lam):
        ch = []
        for it in items:
            best = None
            for j, o in enumerate(it['opts']):
                v = it['S'] * o['noise'] + lam * o['bytes']
                if best is None or v < best[0] - 1e-300:
                    best = (v, j)
            ch.append(best[1])
        return ch
    # find lambda bounds yielding <= budget
    lo = 0.0
    hi = max(it['S'] * max(o['noise'] for o in it['opts']) /
             max(1.0, min(o['bytes'] for o in it['opts'])) for it in items) * 1e8 + 1e-12
    ch = choose(hi)
    tot = sum(it['opts'][c]['bytes'] for it, c in zip(items, ch))
    for _ in range(140):
        mid = math.sqrt(max(1e-300, lo * hi)) if lo > 0 else hi * 1e-6
        c2 = choose(mid)
        t2 = sum(it['opts'][c]['bytes'] for it, c in zip(items, c2))
        if t2 <= total_budget:
            hi = mid; ch = c2; tot = t2
        else:
            lo = mid
            if hi <= 1e-300:
                break
    # ensure <= budget; if binary search failed due huge step, start from minimum option and greedy fill
    if tot > total_budget:
        ch = [0] * len(items)
        tot = sum(it['opts'][0]['bytes'] for it in items)
    # greedy upgrades with best marginal S*(noise_cur-noise_next)/extra until slack < smallest usable
    while True:
        resid = total_budget - tot
        best = None
        for i, (it, c) in enumerate(zip(items, ch)):
            cur = it['opts'][c]
            for j in range(c + 1, len(it['opts'])):
                o = it['opts'][j]
                extra = o['bytes'] - cur['bytes']
                if extra <= 0 or extra > resid:
                    continue
                gain = it['S'] * (cur['noise'] - o['noise'])
                if gain <= 0:
                    continue
                score = gain / extra
                if best is None or score > best[0]:
                    best = (score, i, j, extra)
        if best is None:
            break
        _, i, j, extra = best
        ch[i] = j; tot += extra
        if total_budget - tot < 50_000:
            # still scan once in case smaller expert steps fit
            pass
    slack = total_budget - tot
    # build allocation records
    layers = {str(L): {} for L in range(C.N_LAYERS)}
    spine_counts = {'int8': 0, 'col128_4.0': 0}
    expert_counts = {f'{r:g}': 0 for r in C.EXPERT_RATES}
    expert_payload = 0; expert_total = 0; spine_total = 0; pred_mse = 0.0
    for it, j in zip(items, ch):
        r = it['row']; o = it['opts'][j]; L = int(r['layer']); nm = str(r['name'])
        pred_mse += it['S'] * o['noise']
        if r['group'] == 'spine':
            key = nm
            layers[str(L)][key] = dict(name=key, group='spine', type=r['type'],
                                       M=int(r['M']), N=int(r['N']), params=int(r['M'])*int(r['N']),
                                       kind=o['kind'], rate=float(o['rate']), bytes=int(o['bytes']),
                                       noise=float(o['noise']), true_mse=it['S'],
                                       sensitivity=float(r.get('exact_out_energy', it['S'])))
            if o['kind'] == 'int8': spine_counts['int8'] += 1
            else: spine_counts['col128_4.0'] += 1
            spine_total += o['bytes']
        else:
            direction = r['direction']; e = int(r['expert'])
            # key format used by build: up.{e} / down.{e}
            key = f'{direction}.{e}'
            layers[str(L)][key] = dict(name=key, group='expert', direction=direction, expert=e,
                                       M=int(r['M']), N=int(r['N']), params=int(r['M'])*int(r['N']),
                                       kind='welq', rate=float(o['rate']), bytes=int(o['bytes']),
                                       noise=float(o['noise']), true_mse=it['S'],
                                       sensitivity=float(r.get('exact_out_energy', it['S'])))
            expert_counts[f"{o['rate']:g}"] += 1
            expert_total += o['bytes']
    assert sum(spine_counts.values()) == 116
    assert sum(expert_counts.values()) == 5888
    assert spine_total + expert_total + C.FIXED_LAYERS <= budget, (spine_total, expert_total, budget)
    assert slack <= 2_000_000, slack
    avg_bpw = sum(int(it['row']['M'])*int(it['row']['N']) for it in items if it['row']['group']=='expert')  # check
    exp_params = 5888 * 1920 * 2688
    exp_payload = sum(layers[str(L)][k]['bytes'] - 2*(int(layers[str(L)][k]['M'])+int(layers[str(L)][k]['N'])) - 4
                      for L in range(C.N_LAYERS) for k in layers[str(L)] if k.startswith(('up.','down.')))
    expert_avg_bpw = exp_payload * 8.0 / exp_params
    return dict(kind='allocation151', tier=tier, text_ceiling=int(budget),
                fixed_layer_bytes=C.FIXED_LAYERS, spine_bytes=int(spine_total),
                expert_bytes=int(expert_total), total_text_bytes=int(C.FIXED_LAYERS + spine_total + expert_total),
                slack_bytes=int(slack), spine_counts=spine_counts, expert_counts=expert_counts,
                expert_avg_bpw=float(expert_avg_bpw), predicted_mse=float(pred_mse),
                noise_curve=NOISE, spine_options=SPINE_OPTIONS, layers=layers)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tiers', default='2.0,2.25,2.5'); args = ap.parse_args()
    out = C.RES / 'step1_alloc151.jsonl'
    if out.exists(): out.unlink()
    t0 = time.time()
    rows = [r for r in C.rows(C.RES / 'step1_sens151.jsonl') if r.get('kind') == 'sens151_matrix']
    assert len(rows) == 116 + 5888, len(rows)
    for tier in args.tiers.split(','):
        budget = C.BUCKETS[tier]['text_layers']
        alloc = allocate(tier, rows, budget)
        p = C.WORK / f'allocation151_{tier}.json'
        p.write_text(json.dumps(alloc, indent=1, sort_keys=True))
        rec = {k: v for k, v in alloc.items() if k != 'layers'}
        rec['authoritative_json'] = str(p); rec['wall_s'] = round(time.time() - t0, 1)
        C.append(out, rec)
        print(f'[alloc151] {tier} spine={alloc["spine_counts"]} exp={alloc["expert_counts"]} '
              f'avg={alloc["expert_avg_bpw"]:.4f} slack={alloc["slack_bytes"]}', flush=True)
    print('ALLOC151 DONE', flush=True)


if __name__ == '__main__':
    main()
