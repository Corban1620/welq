"""exp120 Step 0.1 analysis: Agentic Coding per-layer/band swap attribution,
v118 expert allocation audit, Agentic routing-weighted 2.0bpw stuck fraction,
and cal512 >=4096 hit coverage on the Agentic routing distribution."""
from __future__ import annotations
import sys, json, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / 'exp_opt/exp_opt120/results'

def loadj(name):
    return [json.loads(l) for l in open(RES / name) if l.strip()]

def main():
    runs = {r['run']: r for r in loadj('step0_swaps120.jsonl')}
    alloc = loadj('step0_alloc120.jsonl')
    routing = {r['layer']: r for r in loadj('step0_routing120.jsonl')}
    a1 = loadj('stepA1_summary119.jsonl') if (RES / 'stepA1_summary119.jsonl').exists() else None
    # reference Mia from exp119 results
    mia_ref = json.loads(open(ROOT / 'exp_opt/exp_opt119/results/stepA1_runs.jsonl').readline())
    # find mia_base record
    mia_kl = None
    for l in open(ROOT / 'exp_opt/exp_opt119/results/stepA1_runs.jsonl'):
        if not l.strip(): continue
        r = json.loads(l)
        if r.get('run') == 'mia_base':
            mia_kl = r['overall']['kl_nats_per_token']
    assert mia_kl is not None
    vbase = runs['welq118_base']['overall']
    base_kl = vbase['kl_nats_per_token']
    rows = []
    contrib = {}
    for L in range(20, 30):
        o = runs[f'swap_L{L}']['overall']
        contrib[L] = base_kl - o['kl_nats_per_token']
    worst_L = int(max(contrib, key=lambda k: contrib[k]))
    for run in ['welq118_base'] + [f'swap_L{L}' for L in range(20, 30)] + ['swap_L20_29_gu', 'swap_L20_29_dn']:
        o = runs[run]['overall']
        rec = dict(kind='step0_swap_row120', run=run, kl=o['kl_nats_per_token'],
                   delta_vs_v118=o['kl_nats_per_token'] - base_kl,
                   v118_gain_if_swapped=base_kl - o['kl_nats_per_token'],
                   top1=o['top1_agreement_pct'], delta_top1=o['top1_agreement_pct'] - vbase['top1_agreement_pct'],
                   delta_ppl_pct=o['delta_ppl_pct'],
                   share_of_band_gap_pct=(100.0 * (base_kl - o['kl_nats_per_token']) / max(base_kl - mia_kl, 1e-30))
                   if run.startswith('swap_L') and run[6:].isdigit() else None,
                   assistant_tokens=o['assistant_tokens'], bf16_ppl=o['bf16_ppl'], quant_ppl=o['quant_ppl'])
        rows.append(rec)
    summary = dict(kind='step0_summary120', layer_worst_Lstar=worst_L,
                   layer_contrib={str(k): v for k, v in contrib.items()},
                   v118_agentic_kl=base_kl, mia_agentic_kl=mia_kl,
                   v118_minus_mia_kl=base_kl - mia_kl,
                   v118_minus_mia_kl_pct=100.0 * (base_kl / mia_kl - 1.0),
                   v118_top1=vbase['top1_agreement_pct'],
                   band_gateup_delta=runs['swap_L20_29_gu']['overall']['kl_nats_per_token'] - base_kl,
                   band_down_delta=runs['swap_L20_29_dn']['overall']['kl_nats_per_token'] - base_kl,
                   swaps=rows,
                   note='Step 0.1 Agentic eval uses exp119 forensic batching (max_padded=6000, max_batch=4); '
                        'Step 0.2/Step 2 eval uses max_padded=16000,max_batch=8 v118 baseline 0.2255304694.')
    with open(RES / 'step0_summary120.jsonl', 'w') as f: f.write(json.dumps(summary, sort_keys=True) + '\n')
    # allocation audit
    byL_alloc = {a['layer']: a for a in alloc}
    alloc_audit = []
    pooled = dict(route_total=0, route_20=0, w_total=0.0, w_20=0.0,
                  top16_n=0, top16_20=0, top32_n=0, top32_20=0, top64_n=0, top64_20=0,
                  active_n=0, active_20=0)
    for L in range(20, 30):
        a = byL_alloc[L]; rt = routing[L]
        counts = rt['counts']; wm = rt['wm']
        rates = a.get('rates')
        # reconstruct rates from allocation counts? step0_alloc did not include rates; use v118 layer meta via stored? load json? use torch.load heavy? we read alloc only; let's derive from step0_alloc? check keys
        # step0_alloc120 fields: n_2_0/2_5/3_0/counts_t only. We need per-expert rates: load v118 layer meta.
        import torch
        vm = torch.load(str(ROOT / f'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118/layer_{L:02d}.pt'),
                        map_location='cpu', weights_only=False)['meta']
        rates_l = [float(x) for x in vm['rates']]
        tot_routes = int(sum(counts)); tot_w = float(sum(wm))
        r20 = int(sum(c for c, r in zip(counts, rates_l) if abs(r - 2.0) < 1e-9))
        w20 = float(sum(w for w, r in zip(wm, rates_l) if abs(r - 2.0) < 1e-9))
        order = sorted(range(256), key=lambda e: (-counts[e], -wm[e], e))
        def top_frac(K):
            sel = order[:K]; return sum(1 for e in sel if abs(rates_l[e] - 2.0) < 1e-9)
        active = [e for e in range(256) if counts[e] > 0]
        a20 = sum(1 for e in active if abs(rates_l[e] - 2.0) < 1e-9)
        # cal512 coverage using counts_t from layer meta (v118 cal512 teacher counts)
        ct = vm['counts_t']
        hit1 = [e for e in range(256) if float(ct[e]) >= 1.0]
        hit4096 = [e for e in range(256) if float(ct[e]) >= 4096.0]
        def cov(sel_set):
            return (dict(route_hit_pct=100.0 * sum(counts[e] for e in sel_set) / max(tot_routes, 1),
                         weight_mass_hit_pct=100.0 * sum(wm[e] for e in sel_set) / max(tot_w, 1e-30),
                         expert_hit=len(sel_set)))
        rec = dict(kind='step0_alloc_audit120', layer=L, type=a['type'],
                   n_2_0=int(vm['n_2_0']), n_2_5=int(vm['n_2_5']), n_3_0=int(vm['n_3_0']),
                   expert_frac_2_0_pct=100.0 * vm['n_2_0'] / 256.0,
                   route_weighted_2_0_pct=100.0 * r20 / max(tot_routes, 1),
                   weight_mass_2_0_pct=100.0 * w20 / max(tot_w, 1e-30),
                   active_experts=int(len(active)),
                   active_experts_2_0_pct=100.0 * a20 / max(len(active), 1),
                   top16_2_0_pct=100.0 * top_frac(16) / 16.0,
                   top32_2_0_pct=100.0 * top_frac(32) / 32.0,
                   top64_2_0_pct=100.0 * top_frac(64) / 64.0,
                   agentic_route_total=int(tot_routes),
                   cal512_hit_1=cov(hit1),
                   cal512_hit_4096=cov(hit4096),
                   counts_t_sum_v118=int(sum(ct)))
        alloc_audit.append(rec)
        pooled['route_total'] += tot_routes; pooled['route_20'] += r20
        pooled['w_total'] += tot_w; pooled['w_20'] += w20
        pooled['top16_n'] += 16; pooled['top16_20'] += top_frac(16)
        pooled['top32_n'] += 32; pooled['top32_20'] += top_frac(32)
        pooled['top64_n'] += 64; pooled['top64_20'] += top_frac(64)
        pooled['active_n'] += len(active); pooled['active_20'] += a20
    pooled_rec = dict(kind='step0_alloc_pooled120', layers='20-29',
                      route_weighted_2_0_pct=100.0 * pooled['route_20'] / max(pooled['route_total'], 1),
                      weight_mass_2_0_pct=100.0 * pooled['w_20'] / max(pooled['w_total'], 1e-30),
                      top16_2_0_pct=100.0 * pooled['top16_20'] / max(pooled['top16_n'], 1),
                      top32_2_0_pct=100.0 * pooled['top32_20'] / max(pooled['top32_n'], 1),
                      top64_2_0_pct=100.0 * pooled['top64_20'] / max(pooled['top64_n'], 1),
                      active_experts_2_0_pct=100.0 * pooled['active_20'] / max(pooled['active_n'], 1),
                      cal512_route_hit1_pct=sum(r['cal512_hit_1']['route_hit_pct'] * r['agentic_route_total'] for r in alloc_audit)
                      / max(pooled['route_total'], 1),
                      cal512_route_hit4096_pct=sum(r['cal512_hit_4096']['route_hit_pct'] * r['agentic_route_total'] for r in alloc_audit)
                      / max(pooled['route_total'], 1))
    with open(RES / 'step0_alloc_audit120.jsonl', 'w') as f:
        for r in alloc_audit: f.write(json.dumps(r, sort_keys=True) + '\n')
        f.write(json.dumps(pooled_rec, sort_keys=True) + '\n')
    print(json.dumps({k: summary[k] for k in ('layer_worst_Lstar','v118_agentic_kl','mia_agentic_kl',
                                               'v118_minus_mia_kl','v118_minus_mia_kl_pct',
                                               'band_gateup_delta','band_down_delta')}, indent=1))
    print(json.dumps(pooled_rec, indent=1, sort_keys=True))
    for r in alloc_audit:
        print('L%d n20/25/30 %d/%d/%d route20 %.1f%% top32_20 %.1f%% cal512>=4096 route %.1f%%' %
              (r['layer'], r['n_2_0'], r['n_2_5'], r['n_3_0'], r['route_weighted_2_0_pct'],
               r['top32_2_0_pct'], r['cal512_hit_4096']['route_hit_pct']))

if __name__ == '__main__':
    main()
