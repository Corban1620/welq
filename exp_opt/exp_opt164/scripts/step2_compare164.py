"""exp164 Step 2: quality showdown exp164 vs exp151 on identical BF16 teacher/eval suites."""
from __future__ import annotations
import os, sys, json, math, statistics
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt164/scripts')]
import common164 as C

TIERS = C.TIERS
TAG = {'2.0': '2.0', '2.25': '2.25', '2.5': '2.5'}


def dom_map(r):
    return {d['domain']: float(d['kl_nats_per_token']) for d in r['per_domain']}


def main():
    out = C.RES / 'step2_compare164.jsonl'
    if out.exists(): out.unlink()
    ev = {}
    for l in open(C.RES / 'step3_eval164.jsonl'):
        r = json.loads(l)
        if r.get('kind') == 'eval_model164': ev[r['model_label']] = r
    wt = {}
    for l in open(C.RES / 'step3_wt2_164.jsonl'):
        r = json.loads(l)
        if r.get('kind') == 'eval_wt2_164': wt[r['model_label']] = r
    old_ev = {}
    old_wt = {}
    for t in TIERS:
        r = [json.loads(x) for x in open(C.EXP151 / f'results/step2_eval_welq{t}.jsonl') if x.strip()][-1]
        old_ev[t] = r
        r2 = [json.loads(x) for x in open(C.EXP151 / f'results/step2_eval_wt2_welq{t}.jsonl') if x.strip()][-1]
        old_wt[t] = r2
    # map exp164 labels
    ev_new = {}
    wt_new = {}
    for t in TIERS:
        lab = f'welq_cascade3_30b_{t}bpw_exp164'
        if lab not in ev:
            # accept first label if only one per tier present by model_path
            cand = [r for r in ev.values() if f'_{t}bpw' in r['model_label']]
            assert len(cand) == 1, (t, list(ev))
            ev_new[t] = cand[0]; wt_new[t] = [r for r in wt.values() if r['model_label'] == cand[0]['model_label']][0]
        else:
            ev_new[t] = ev[lab]; wt_new[t] = wt[lab]
    # verify teacher/suite alignment
    for t in TIERS:
        assert ev_new[t]['eval_suite_sha256'] == old_ev[t]['eval_suite_sha256']
        assert ev_new[t]['teacher_cache_sha256'] == old_ev[t]['teacher_cache_sha256']
        assert wt_new[t]['teacher_sha256'] == old_wt[t]['teacher_sha256']
        assert wt_new[t]['wt2_tokens_sha256'] == old_wt[t]['wt2_tokens_sha256']
    # ensure new checkpoints use locked safe bytes
    from welq.io.checkpoint import load_struct_safetensors
    metrics = {}
    for t in TIERS:
        a = ev_new[t]['overall']; b = old_ev[t]['overall']
        aw = wt_new[t]; bw = old_wt[t]
        da, db = dom_map(ev_new[t]), dom_map(old_ev[t])
        dom_wins = sum(int(da[k] < db[k]) for k in da if k in db)
        newer_metrics = {
            'mean_kl': (a['mean_kl'], b['mean_kl'], a['mean_kl'] < b['mean_kl']),
            'median_kl': (a['median_kl'], b['median_kl'], a['median_kl'] < b['median_kl']),
            'top1_pct': (a['top1_agreement_pct'], b['top1_agreement_pct'], a['top1_agreement_pct'] > b['top1_agreement_pct']),
            'ppl': (a['quant_ppl'], b['quant_ppl'], a['quant_ppl'] < b['quant_ppl']),
            'wt2_ppl': (aw['quant_ppl'], bw['quant_ppl'], aw['quant_ppl'] < bw['quant_ppl']),
            'wt2_mean_kl': (aw['mean_kl'], bw['mean_kl'], aw['mean_kl'] < bw['mean_kl']),
            'wt2_median_kl': (aw['median_kl'], bw['median_kl'], aw['median_kl'] < bw['median_kl']),
            'wt2_top1_pct': (aw['top1_agreement_pct'], bw['top1_agreement_pct'], aw['top1_agreement_pct'] > bw['top1_agreement_pct']),
        }
        bytes_new = int(ev_new[t]['checkpoint_bytes']); bytes_old = int(old_ev[t]['checkpoint_bytes'])
        metrics[t] = dict(model_label=ev_new[t]['model_label'], bytes_new=bytes_new, bytes_old=bytes_old,
                          bytes_le_exp151=bool(bytes_new <= bytes_old),
                          overall_new=a, overall_old=b, wt2_new={k: aw[k] for k in ('quant_ppl','mean_kl','median_kl','top1_agreement_pct','delta_ppl_pct')},
                          wt2_old={k: bw[k] for k in ('quant_ppl','mean_kl','median_kl','top1_agreement_pct','delta_ppl_pct')},
                          comparisons=newer_metrics, domain_kl_wins=dom_wins,
                          metrics_win_count=sum(int(v[2]) for v in newer_metrics.values()),
                          all_metrics_strictly_better=all(v[2] for v in newer_metrics.values()))
    # strict monotonic ladder across 2.5 < 2.25 < 2.0 (quality improves with bytes)
    order = ('2.5', '2.25', '2.0')
    ladder_defs = {
        'mean_kl': ('lower', lambda t: ev_new[t]['overall']['mean_kl']),
        'median_kl': ('lower', lambda t: ev_new[t]['overall']['median_kl']),
        'top1_pct': ('higher', lambda t: ev_new[t]['overall']['top1_agreement_pct']),
        'ppl': ('lower', lambda t: ev_new[t]['overall']['quant_ppl']),
        'wt2_ppl': ('lower', lambda t: wt_new[t]['quant_ppl']),
        'wt2_mean_kl': ('lower', lambda t: wt_new[t]['mean_kl']),
        'wt2_median_kl': ('lower', lambda t: wt_new[t]['median_kl']),
        'wt2_top1_pct': ('higher', lambda t: wt_new[t]['top1_agreement_pct']),
    }
    ladder = {}
    for name, (direction, fn) in ladder_defs.items():
        vals = [float(fn(t)) for t in order]
        if direction == 'lower':
            ok = vals[0] < vals[1] < vals[2]
        else:
            ok = vals[0] > vals[1] > vals[2]
        ladder[name] = dict(direction=direction, order=list(order), values=vals, pass_=bool(ok))
    rec = dict(kind='compare164', tiers=metrics, ladder=ladder,
               ladder_pass=bool(all(v['pass_'] for v in ladder.values())),
               each_tier_all_metrics_strictly_better_exp151=bool(all(metrics[t]['all_metrics_strictly_better'] for t in TIERS)),
               bytes_le_exp151_all=bool(all(metrics[t]['bytes_le_exp151'] for t in TIERS)),
               quality_gate=bool(all(v['pass_'] for v in ladder.values()) and
                                 all(metrics[t]['all_metrics_strictly_better'] for t in TIERS) and
                                 all(metrics[t]['bytes_le_exp151'] for t in TIERS)))
    C.append(out, rec)
    print('COMPARE164', json.dumps({k: rec[k] for k in ('ladder_pass','each_tier_all_metrics_strictly_better_exp151','bytes_le_exp151_all','quality_gate')}, sort_keys=True), flush=True)
    for t in TIERS:
        m = metrics[t]
        print(f'[compare164] {t} bytes {m["bytes_new"]} vs {m["bytes_old"]} wins {m["metrics_win_count"]}/9 dom {m["domain_kl_wins"]}/11 newKL {m["overall_new"]["mean_kl"]:.6f} old {m["overall_old"]["mean_kl"]:.6f}', flush=True)


if __name__ == '__main__':
    main()
