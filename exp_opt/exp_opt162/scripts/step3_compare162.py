"""exp162 Step 3 quality comparison vs exp159 checkpoints, v146 and verified competitor rows."""
from __future__ import annotations
import os, sys, json, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt162/scripts')]
import common162 as C

EV162 = C.RES / 'step3_eval162.jsonl'
EV159 = C.EXP159 / 'results/step3_eval159.jsonl'


def load_last(path, label):
    rows = [r for r in C.rows(path) if r.get('kind') in ('eval_model162', 'eval_model159')]
    rr = [r for r in rows if r.get('model_label') == label]
    assert rr, (path, label)
    return rr[-1]


def cmp_model(a, b, domain_min_wins=9, require_wt2=True, min_margin_gib=None):
    ao, bo = a['overall'], b['overall']; aw, bw = a['wt2'], b['wt2']
    ad = {d['domain']: d for d in a['per_domain']}; bd = {d['domain']: d for d in b['per_domain']}
    doms = sorted(set(ad) & set(bd)); assert len(doms) == 11, doms
    wins = sum(1 for d in doms if ad[d]['mean_kl'] < bd[d]['mean_kl'])
    per = []
    for d in doms:
        per.append(dict(domain=d, tokens=ad[d]['tokens'], a=ad[d], b=bd[d],
                        delta_mean_kl=ad[d]['mean_kl'] - bd[d]['mean_kl'],
                        a_win=bool(ad[d]['mean_kl'] < bd[d]['mean_kl']),
                        a_ppl=ad[d]['quant_ppl'], b_ppl=bd[d]['quant_ppl']))
    m = dict(
        mean_kl_a=ao['mean_kl'], mean_kl_b=bo['mean_kl'],
        mean_kl_win=bool(ao['mean_kl'] < bo['mean_kl']),
        median_kl_a=ao['median_kl'], median_kl_b=bo['median_kl'],
        median_kl_win=bool(ao['median_kl'] < bo['median_kl']),
        p90_kl_a=ao['p90_kl'], p90_kl_b=bo['p90_kl'],
        p90_kl_win=bool(ao['p90_kl'] < bo['p90_kl']),
        top1_a=ao['top1_pct'], top1_b=bo['top1_pct'],
        top1_win=bool(ao['top1_pct'] > bo['top1_pct']),
        quant_ppl_a=ao['quant_ppl'], quant_ppl_b=bo['quant_ppl'],
        ppl_win=bool(ao['quant_ppl'] < bo['quant_ppl']),
        wt2_ppl_a=aw['quant_ppl'], wt2_ppl_b=bw['quant_ppl'],
        wt2_ppl_win=bool(aw['quant_ppl'] <= bw['quant_ppl']),
        wt2_median_kl_a=aw['median_kl'], wt2_median_kl_b=bw['median_kl'],
        wt2_median_kl_win=bool(aw['median_kl'] <= bw['median_kl']),
        wt2_mean_kl_a=aw['mean_kl'], wt2_mean_kl_b=bw['mean_kl'],
        wt2_mean_kl_win=bool(aw['mean_kl'] <= bw['mean_kl']),
        dom_kl_wins=int(wins), dom_total=len(doms),
        dom_wins_ok=bool(wins >= domain_min_wins),
        bytes_a=a.get('checkpoint_text_bytes'), bytes_b=b.get('checkpoint_text_bytes'),
        bytes_win=bool(a.get('checkpoint_text_bytes') is not None and b.get('checkpoint_text_bytes') is not None
                       and int(a['checkpoint_text_bytes']) < int(b['checkpoint_text_bytes'])),
    )
    margin_gib = ((int(b['checkpoint_text_bytes']) - int(a['checkpoint_text_bytes'])) / 2**30
                  if m['bytes_a'] is not None and m['bytes_b'] is not None else None)
    m['bytes_margin_gib'] = margin_gib
    m['bytes_margin_ok'] = bool(margin_gib is not None and (min_margin_gib is None or margin_gib >= min_margin_gib))
    req = [m['mean_kl_win'], m['median_kl_win'], m['top1_win'], m['dom_wins_ok'],
           m['bytes_win'], m['bytes_margin_ok']]
    if require_wt2:
        req += [m['wt2_ppl_win'], m['wt2_median_kl_win']]
    return per, m, bool(all(req))


def main():
    out = C.RES / 'step3_compare162.jsonl'
    if out.exists(): out.unlink()
    m = {k: load_last(EV162, k) for k in ('welq250', 'welq280', 'welq300', 'v146')}
    ref159 = {k: load_last(EV159, k) for k in ('welq250', 'welq280', 'welq300', 'v146', 'sc260', 'sc312', 'ab302')}
    m.update({k: ref159[k] for k in ('sc260', 'sc312', 'ab302')})
    # v146 teacher-cache verification vs exp159 exact row
    v162 = m['v146']; v159 = ref159['v146']
    checks = [
        ('overall_mean_kl', abs(v162['overall']['mean_kl'] - v159['overall']['mean_kl'])),
        ('overall_median_kl', abs(v162['overall']['median_kl'] - v159['overall']['median_kl'])),
        ('overall_p90_kl', abs(v162['overall']['p90_kl'] - v159['overall']['p90_kl'])),
        ('overall_top1_pct', abs(v162['overall']['top1_pct'] - v159['overall']['top1_pct'])),
        ('wt2_quant_ppl', abs(v162['wt2']['quant_ppl'] - v159['wt2']['quant_ppl'])),
        ('wt2_median_kl', abs(v162['wt2']['median_kl'] - v159['wt2']['median_kl'])),
    ]
    v146_check = dict(expected_from_exp159=dict(mean_kl=v159['overall']['mean_kl'],
                       median_kl=v159['overall']['median_kl'], top1_pct=v159['overall']['top1_pct'],
                       wt2_quant_ppl=v159['wt2']['quant_ppl']),
                       actual=dict(mean_kl=v162['overall']['mean_kl'],
                       median_kl=v162['overall']['median_kl'], top1_pct=v162['overall']['top1_pct'],
                       wt2_quant_ppl=v162['wt2']['quant_ppl']),
                       abs_diffs={k: float(v) for k, v in checks},
                       max_abs_diff=float(max(v for _, v in checks)),
                       pass_=bool(all(v <= 1e-5 for _, v in checks)))
    per312, c312, pass312 = cmp_model(m['welq300'], m['sc312'], 10, True, 1.0)
    perab, cab, passab = cmp_model(m['welq300'], m['ab302'], 10, True, 1.20)
    per250, c250, pass250 = cmp_model(m['welq250'], m['sc260'], 9, True, 0.80)
    # strict monotonic ladder 3.00 < 2.80 < 2.50 < v146
    keys = ('welq300', 'welq280', 'welq250', 'v146')
    def streak(metric, lower_better=True, section='overall'):
        vals = {k: float(m[k][section][metric]) for k in keys}
        seq = [vals[k] for k in keys]
        ok = all(a < b for a, b in zip(seq, seq[1:])) if lower_better else all(a > b for a, b in zip(seq, seq[1:]))
        return vals, bool(ok)
    ladder_detail = {}
    for metric, section, lower in (
        ('mean_kl', 'overall', True), ('median_kl', 'overall', True), ('p90_kl', 'overall', True),
        ('top1_pct', 'overall', False), ('quant_ppl', 'wt2', True), ('median_kl', 'wt2', True),
    ):
        name = f'{section}_{metric}'
        vals, ok = streak(metric, lower, section)
        ladder_detail[name] = dict(values=vals, pass_=ok, direction='lower' if lower else 'higher')
    ladder = all(v['pass_'] for v in ladder_detail.values())
    bytes_ok = all(m[k]['checkpoint_text_bytes'] <= C.CEIL[t] for k, t in
                   (('welq250', '2.50'), ('welq280', '2.80'), ('welq300', '3.00')))
    exact_valid = bool(v146_check['pass_'])
    rec = dict(kind='compare162',
               models={k: dict(label=k, kind=v['model_kind'], bytes=v['checkpoint_text_bytes'],
                               overall=v['overall'], wt2=v['wt2'], per_domain=v['per_domain'])
                       for k, v in m.items()},
               exp159_models={k: dict(label=k, kind=ref159[k]['model_kind'],
                                      bytes=ref159[k]['checkpoint_text_bytes'],
                                      overall=ref159[k]['overall'], wt2=ref159[k]['wt2'],
                                      per_domain=ref159[k]['per_domain'])
                              for k in ('welq250', 'welq280', 'welq300')},
               v146_teacher_cache_check=v146_check,
               vs_sc312=dict(metrics=c312, per_domain=per312, pass_=pass312),
               vs_ab302=dict(metrics=cab, per_domain=perab, pass_=passab),
               vs_sc260=dict(metrics=c250, per_domain=per250, pass_=pass250),
               monotonic_ladder=ladder_detail, monotonic_pass=bool(ladder),
               bytes_ok=bool(bytes_ok),
               bytes_margins_gib=dict(welq250_vs_sc260=c250['bytes_margin_gib'],
                                      welq300_vs_sc312=c312['bytes_margin_gib'],
                                      welq300_vs_ab302=cab['bytes_margin_gib']),
               quality_pass=bool(ladder and pass312 and passab and pass250 and bytes_ok and exact_valid),
               gate_300_beats_both=bool(pass312 and passab),
               gate_250_beats_sc260=bool(pass250),
               gate_ladder=bool(ladder), gate_v146_repro=bool(exact_valid),
               gate_bytes=bool(bytes_ok))
    C.append(out, rec)
    print('COMPARE162', json.dumps(dict(
        quality_pass=rec['quality_pass'], gate_300_beats_both=rec['gate_300_beats_both'],
        gate_250_beats_sc260=rec['gate_250_beats_sc260'], gate_ladder=ladder,
        gate_v146_repro=exact_valid, bytes_ok=bytes_ok,
        ladder={k: v['values'] for k, v in ladder_detail.items()},
        c312={k: c312[k] for k in ('mean_kl_win','median_kl_win','top1_win','wt2_ppl_win','wt2_median_kl_win','dom_kl_wins','bytes_margin_gib')},
        cab={k: cab[k] for k in ('mean_kl_win','median_kl_win','top1_win','wt2_ppl_win','wt2_median_kl_win','dom_kl_wins','bytes_margin_gib')},
        c250={k: c250[k] for k in ('mean_kl_win','median_kl_win','top1_win','wt2_ppl_win','wt2_median_kl_win','dom_kl_wins','bytes_margin_gib')},
        v146_check=v146_check), sort_keys=True), flush=True)

if __name__ == '__main__':
    main()
