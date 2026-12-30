"""exp164 surgical spine allocator: KL-weighted spine protection, expert codes preserved.

Budget = exp151 locked text-layer bytes (equal or fewer bytes than exp151).
Routed-expert rate/byte allocation is preserved from exp151 so only spine matrices
(kind int8 <-> col128 4.0 and their exact bytes) change; selected by KL-weighted
true-MSE sensitivity under the exact ceiling.
"""
from __future__ import annotations
import os, sys, json, time, math, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt164/scripts')]
import common164 as C
from step1_alloc164 import load_kl_weights, SPINE_OPTIONS


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tiers', default='2.0,2.25,2.5')
    args = ap.parse_args()
    out = C.RES / 'step1_alloc164_spine.jsonl'
    if out.exists(): out.unlink()
    t0 = time.time()
    sens_rows = [r for r in C.rows(C.EXP151 / 'results/step1_sens151.jsonl')
                 if r.get('kind') == 'sens151_matrix' and r.get('group') == 'spine']
    assert len(sens_rows) == 116
    lr, klw, mean_kl = load_kl_weights()
    for tier in args.tiers.split(','):
        old = json.load(open(C.EXP151 / f'work/allocation151_{tier}.json'))
        budget = int(old['total_text_bytes'])  # equal bytes to exp151 stored text layers
        expert_bytes = int(old['expert_bytes'])
        spine_budget = budget - C.FIXED_LAYERS - expert_bytes
        items = []
        for r in sens_rows:
            L = int(r['layer'])
            base = max(1e-30, float(r.get('true_mse', 0.0)) or float(r.get('exact_out_energy', 0.0)))
            S = base * float(klw[L])
            M, N = int(r['M']), int(r['N'])
            opts = sorted([dict(kind=o['kind'], rate=o['rate'], noise=o['noise'],
                         bytes=C.matrix_bytes(o['kind'], M, N, o['rate'])) for o in SPINE_OPTIONS],
                         key=lambda o: o['bytes'])
            items.append(dict(row=r, S=S, base=base, klw=float(klw[L]), opts=opts))
        def choose(lam):
            ch = []
            for it in items:
                best = None
                for j, o in enumerate(it['opts']):
                    v = it['S'] * o['noise'] + lam * o['bytes']
                    if best is None or v < best[0] - 1e-300: best = (v, j)
                ch.append(best[1])
            return ch
        lo = 0.0
        hi = max(it['S'] * max(o['noise'] for o in it['opts']) /
                 max(1.0, min(o['bytes'] for o in it['opts'])) for it in items) * 1e8 + 1e-12
        ch = choose(hi); tot = sum(it['opts'][c]['bytes'] for it, c in zip(items, ch))
        for _ in range(140):
            mid = math.sqrt(max(1e-300, lo * hi)) if lo > 0 else hi * 1e-6
            c2 = choose(mid); t2 = sum(it['opts'][c]['bytes'] for it, c in zip(items, c2))
            if t2 <= spine_budget: hi = mid; ch = c2; tot = t2
            else: lo = mid
        if tot > spine_budget:
            ch = [0] * len(items); tot = sum(it['opts'][0]['bytes'] for it in items)
        def greedy_fill(ch0, tot0, excluded=()):
            ch1 = list(ch0); tot1 = tot0
            while True:
                resid = spine_budget - tot1; best = None
                for i, (it, c) in enumerate(zip(items, ch1)):
                    if i in excluded: continue
                    cur = it['opts'][c]
                    for j in range(c + 1, len(it['opts'])):
                        o = it['opts'][j]; extra = o['bytes'] - cur['bytes']
                        if extra <= 0 or extra > resid: continue
                        gain = it['S'] * (cur['noise'] - o['noise'])
                        if gain <= 0: continue
                        sc = gain / extra
                        if best is None or sc > best[0]: best = (sc, i, j, extra)
                if best is None: break
                _, i, j, extra = best; ch1[i] = j; tot1 += extra
            return ch1, tot1
        ch, tot = greedy_fill(ch, tot)
        # local search: downgrade one int8 selection and refill to tighten slack <=2MB
        best_ch, best_tot = list(ch), tot
        best_res = spine_budget - tot
        for i, (it, c) in enumerate(zip(items, ch)):
            if c == 0: continue
            ch2 = list(ch); tot2 = tot - (it['opts'][c]['bytes'] - it['opts'][0]['bytes'])
            ch2[i] = 0
            ch2, tot2 = greedy_fill(ch2, tot2, excluded=(i,))
            res2 = spine_budget - tot2
            if res2 < best_res:
                best_res = res2; best_ch, best_tot = ch2, tot2
            # try also allowing i to be upgraded again after others filled? skip
        ch, tot = best_ch, best_tot
        slack = spine_budget - tot
        if slack > 1_500_000:
            # pairwise downgrade search (still deterministic, small)
            base_ch = list(ch); base_tot = tot
            hi = [i for i, (it, c) in enumerate(zip(items, ch)) if c > 0]
            for ii in range(len(hi)):
                for jj in range(ii + 1, len(hi)):
                    i1, i2 = hi[ii], hi[jj]
                    ch2 = list(base_ch); tot2 = base_tot
                    for i in (i1, i2):
                        c = ch2[i]; it = items[i]
                        tot2 -= it['opts'][c]['bytes'] - it['opts'][0]['bytes']; ch2[i] = 0
                    ch2, tot2 = greedy_fill(ch2, tot2, excluded=(i1, i2))
                    res2 = spine_budget - tot2
                    if res2 < best_res:
                        best_res = res2; best_ch, best_tot = ch2, tot2
            ch, tot = best_ch, best_tot
            slack = spine_budget - tot
        new_layers = json.loads(json.dumps(old['layers']))
        spine_counts = {'int8': 0, 'col128_4.0': 0}
        spine_total = 0; pred_mse = 0.0; changed = []
        for it, j in zip(items, ch):
            r = it['row']; o = it['opts'][j]; L = str(int(r['layer'])); key = str(r['name'])
            prev = old['layers'][L][key]
            ent = dict(prev)
            ent.update(kind=o['kind'], rate=float(o['rate']), bytes=int(o['bytes']),
                       noise=float(o['noise']), true_mse=it['base'], kl_weight=it['klw'])
            new_layers[L][key] = ent
            spine_counts['int8' if o['kind'] == 'int8' else 'col128_4.0'] += 1
            spine_total += o['bytes']; pred_mse += it['S'] * o['noise']
            if prev['kind'] != ent['kind'] or float(prev['rate']) != float(ent['rate']):
                changed.append(dict(layer=int(L), name=key, old_kind=prev['kind'], old_rate=float(prev['rate']),
                                    old_bytes=int(prev['bytes']), new_kind=ent['kind'],
                                    new_rate=float(ent['rate']), new_bytes=int(ent['bytes'])))
        total_text = C.FIXED_LAYERS + spine_total + expert_bytes
        assert total_text <= budget
        assert int(C.BUCKETS[tier]['text_layers']) - total_text <= 2_000_000, (tier, C.BUCKETS[tier]['text_layers'] - total_text)
        rec = dict(kind='allocation164_surgical', tier=tier, text_ceiling=int(C.BUCKETS[tier]['text_layers']),
                   exp151_total_text_bytes=budget, fixed_layer_bytes=C.FIXED_LAYERS,
                   spine_bytes=int(spine_total), expert_bytes=int(expert_bytes),
                   total_text_bytes=int(total_text), slack_bytes_vs_exp151=int(budget - total_text),
                   slack_bytes_vs_ceiling=int(C.BUCKETS[tier]['text_layers'] - total_text),
                   spine_counts=spine_counts, expert_counts=old['expert_counts'],
                   expert_avg_bpw=old['expert_avg_bpw'], predicted_mse=float(pred_mse),
                   changed_spine_count=len(changed), changed_spine=changed,
                   sensitivity_method='exp151 true_mse x exp164 exact held-out layer-swap logit-KL; expert rates fixed exp151; spine options free',
                   layers=new_layers)
        p = C.WORK / f'allocation164_{tier}.json'
        p.write_text(json.dumps(rec, indent=1, sort_keys=True))
        # also record compact summary separately
        srec = {k: v for k, v in rec.items() if k not in ('layers', 'changed_spine')}
        srec['changed_spine'] = changed; srec['authoritative_json'] = str(p)
        C.append(out, srec)
        print(f'[alloc_spine164] {tier} spine={spine_counts} changed={len(changed)} '
              f'bytes={total_text}<= {budget} (ceil {C.BUCKETS[tier]["text_layers"]}) '
              f'slack_ceil={srec["slack_bytes_vs_ceiling"]}', flush=True)
    print('ALLOC_SPINE164 DONE', flush=True)


if __name__ == '__main__':
    main()
