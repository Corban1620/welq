"""exp120: cal512 vs cal_long >=4096-hit routing coverage on the Agentic Coding
routing distribution for L20-29, and cal_long teacher count support."""
from __future__ import annotations
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / 'exp_opt/exp_opt120/results'

def main():
    routing = {r['layer']: r for r in (json.loads(l) for l in open(RES / 'step0_routing120.jsonl') if l.strip())}
    cal_long = {r['layer']: r for r in (json.loads(l) for l in open(RES / 'cal_long_counts120.jsonl') if l.strip())}
    rows = []
    pooled = dict(route_total=0, w_total=0.0,
                  cal512_hit1=0, cal512_hit4096=0, cal_long_hit1=0, cal_long_hit4096=0,
                  cal512_w1=0.0, cal512_w4096=0.0, cal_long_w1=0.0, cal_long_w4096=0.0,
                  cal512_experts_hit1=0, cal512_experts_hit4096=0,
                  cal_long_experts_hit1=0, cal_long_experts_hit4096=0)
    import torch
    for L in range(20, 30):
        rt = routing[L]; counts = rt['counts']; wm = rt['wm']
        vm = torch.load(str(ROOT / f'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118/layer_{L:02d}.pt'),
                        map_location='cpu', weights_only=False)['meta']
        ct512 = [float(x) for x in vm['counts_t']]
        ctlong = [float(x) for x in cal_long[L]['counts_t']]
        tot_r = int(sum(counts)); tot_w = float(sum(wm))
        def stats(ct, thr):
            sel = {e for e in range(256) if ct[e] >= thr}
            return (sum(counts[e] for e in sel), sum(wm[e] for e in sel),
                    sum(1 for e in range(256) if ct[e] > 0 and e in sel),
                    sum(1 for e in range(256) if e in sel))
        r512_1 = stats(ct512, 1.0); r512_4 = stats(ct512, 4096.0)
        rlng_1 = stats(ctlong, 1.0); rlng_4 = stats(ctlong, 4096.0)
        row = dict(kind='coverage_row120', layer=L, agentic_route_total=tot_r,
                   cal512_route_hit1_pct=100.0 * r512_1[0] / max(tot_r, 1),
                   cal512_weight_hit1_pct=100.0 * r512_1[1] / max(tot_w, 1e-30),
                   cal512_route_hit4096_pct=100.0 * r512_4[0] / max(tot_r, 1),
                   cal512_weight_hit4096_pct=100.0 * r512_4[1] / max(tot_w, 1e-30),
                   cal512_experts_hit1=int(r512_1[3]), cal512_experts_hit4096=int(r512_4[3]),
                   cal_long_route_hit1_pct=100.0 * rlng_1[0] / max(tot_r, 1),
                   cal_long_weight_hit1_pct=100.0 * rlng_1[1] / max(tot_w, 1e-30),
                   cal_long_route_hit4096_pct=100.0 * rlng_4[0] / max(tot_r, 1),
                   cal_long_weight_hit4096_pct=100.0 * rlng_4[1] / max(tot_w, 1e-30),
                   cal_long_experts_hit1=int(rlng_1[3]), cal_long_experts_hit4096=int(rlng_4[3]),
                   cal512_counts_t_sum=int(sum(ct512)), cal_long_counts_t_sum=int(sum(ctlong)),
                   cal512_nonzero=int(sum(1 for x in ct512 if x > 0)),
                   cal_long_nonzero=int(sum(1 for x in ctlong if x > 0)))
        rows.append(row)
        pooled['route_total'] += tot_r; pooled['w_total'] += tot_w
        pooled['cal512_hit1'] += r512_1[0]; pooled['cal512_hit4096'] += r512_4[0]
        pooled['cal_long_hit1'] += rlng_1[0]; pooled['cal_long_hit4096'] += rlng_4[0]
        pooled['cal512_w1'] += r512_1[1]; pooled['cal512_w4096'] += r512_4[1]
        pooled['cal_long_w1'] += rlng_1[1]; pooled['cal_long_w4096'] += rlng_4[1]
        pooled['cal512_experts_hit1'] += r512_1[2]; pooled['cal512_experts_hit4096'] += r512_4[2]
        pooled['cal_long_experts_hit1'] += rlng_1[2]; pooled['cal_long_experts_hit4096'] += rlng_4[2]
    s = dict(kind='coverage_summary120', layers='20-29',
             route_total=pooled['route_total'], weight_mass_total=pooled['w_total'],
             cal512_route_hit1_pct=100.0 * pooled['cal512_hit1'] / pooled['route_total'],
             cal512_route_hit4096_pct=100.0 * pooled['cal512_hit4096'] / pooled['route_total'],
             cal_long_route_hit1_pct=100.0 * pooled['cal_long_hit1'] / pooled['route_total'],
             cal_long_route_hit4096_pct=100.0 * pooled['cal_long_hit4096'] / pooled['route_total'],
             cal512_weight_hit1_pct=100.0 * pooled['cal512_w1'] / pooled['w_total'],
             cal512_weight_hit4096_pct=100.0 * pooled['cal512_w4096'] / pooled['w_total'],
             cal_long_weight_hit1_pct=100.0 * pooled['cal_long_w1'] / pooled['w_total'],
             cal_long_weight_hit4096_pct=100.0 * pooled['cal_long_w4096'] / pooled['w_total'],
             cal512_experts_hit1=int(pooled['cal512_experts_hit1']),
             cal512_experts_hit4096=int(pooled['cal512_experts_hit4096']),
             cal_long_experts_hit1=int(pooled['cal_long_experts_hit1']),
             cal_long_experts_hit4096=int(pooled['cal_long_experts_hit4096']))
    with open(RES / 'step0_coverage120.jsonl', 'w') as f:
        for r in rows: f.write(json.dumps(r, sort_keys=True) + '\n')
        f.write(json.dumps(s, sort_keys=True) + '\n')
    print(json.dumps(s, indent=1, sort_keys=True))

if __name__ == '__main__':
    main()
