"""exp159 Step 3 comparison + release quality/byte gates."""
from __future__ import annotations
import os, sys, json, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt159/scripts')]
import common159 as C


def load_last(kind_label):
    rows = [r for r in C.rows(C.RES / 'step3_eval159.jsonl') if r.get('kind') == 'eval_model159']
    rr = [r for r in rows if r.get('model_label') == kind_label]
    assert rr, kind_label
    return rr[-1]


def cmp_model(a, b, domain_min_wins=8, need_ppl=True, check_p90=False, require_wt2_median=True):
    ao, bo = a['overall'], b['overall']; aw, bw = a['wt2'], b['wt2']
    ad = {d['domain']: d for d in a['per_domain']}; bd = {d['domain']: d for d in b['per_domain']}
    doms = sorted(set(ad) & set(bd)); assert len(doms) == 11, doms
    wins = sum(1 for d in doms if ad[d]['mean_kl'] < bd[d]['mean_kl'])
    per = []
    for d in doms:
        per.append(dict(domain=d, tokens=ad[d]['tokens'],
                        a=ad[d], b=bd[d],
                        delta_mean_kl=ad[d]['mean_kl'] - bd[d]['mean_kl'],
                        a_win=bool(ad[d]['mean_kl'] < bd[d]['mean_kl']),
                        a_ppl=ad[d]['quant_ppl'], b_ppl=bd[d]['quant_ppl']))
    m = dict(
        mean_kl_a=ao['mean_kl'], mean_kl_b=bo['mean_kl'], mean_kl_win=bool(ao['mean_kl'] < bo['mean_kl']),
        median_kl_a=ao['median_kl'], median_kl_b=bo['median_kl'], median_kl_win=bool(ao['median_kl'] < bo['median_kl']),
        p90_kl_a=ao['p90_kl'], p90_kl_b=bo['p90_kl'], p90_kl_win=bool(ao['p90_kl'] < bo['p90_kl']),
        top1_a=ao['top1_pct'], top1_b=bo['top1_pct'], top1_win=bool(ao['top1_pct'] > bo['top1_pct']),
        quant_ppl_a=ao['quant_ppl'], quant_ppl_b=bo['quant_ppl'], ppl_win=bool(ao['quant_ppl'] < bo['quant_ppl']),
        wt2_ppl_a=aw['quant_ppl'], wt2_ppl_b=bw['quant_ppl'], wt2_ppl_win=bool(aw['quant_ppl'] < bw['quant_ppl']),
        wt2_median_kl_a=aw['median_kl'], wt2_median_kl_b=bw['median_kl'],
        wt2_median_kl_win=bool(aw['median_kl'] < bw['median_kl']),
        wt2_mean_kl_a=aw['mean_kl'], wt2_mean_kl_b=bw['mean_kl'],
        dom_kl_wins=int(wins), dom_total=len(doms),
        dom_wins_ok=bool(wins >= domain_min_wins),
        bytes_a=a.get('checkpoint_text_bytes'), bytes_b=b.get('checkpoint_text_bytes'),
        bytes_win=bool(a.get('checkpoint_text_bytes') is not None and b.get('checkpoint_text_bytes') is not None
                       and int(a['checkpoint_text_bytes']) < int(b['checkpoint_text_bytes'])),
    )
    required = [m['mean_kl_win'], m['median_kl_win'], m['top1_win'],
                m['dom_wins_ok'], m['bytes_win']]
    if require_wt2_median: required.append(m['wt2_median_kl_win'])
    if need_ppl: required.append(m['wt2_ppl_win'])
    if check_p90: required.append(m['p90_kl_win'])
    return per, m, bool(all(required))


def main():
    out = C.RES / 'step3_compare159.jsonl'
    if out.exists(): out.unlink()
    m = {k: load_last(k) for k in ('welq250', 'welq280', 'welq300', 'v146', 'sc260', 'sc312', 'ab302')}
    # 3.00 vs both 3.12 and ab3.02
    per312, c312, pass312 = cmp_model(m['welq300'], m['sc312'], 8, need_ppl=False, check_p90=False, require_wt2_median=True)
    perab, cab, passab = cmp_model(m['welq300'], m['ab302'], 8, need_ppl=False, check_p90=False, require_wt2_median=True)
    per250, c250, pass250 = cmp_model(m['welq250'], m['sc260'], 8, need_ppl=False, check_p90=False, require_wt2_median=True)
    # monotonic KL ladder
    kl = {k: float(m[k]['overall']['mean_kl']) for k in ('welq300', 'welq280', 'welq250', 'v146')}
    mono = bool(kl['welq300'] < kl['welq280'] < kl['welq250'] < kl['v146'])
    mono_med = bool(m['welq300']['overall']['median_kl'] < m['welq280']['overall']['median_kl'] <
                    m['welq250']['overall']['median_kl'] < m['v146']['overall']['median_kl'])
    top1 = {k: float(m[k]['overall']['top1_pct']) for k in ('welq300', 'welq280', 'welq250', 'v146')}
    mono_top1 = bool(top1['welq300'] > top1['welq280'] > top1['welq250'] > top1['v146'])
    wt2ppl = {k: float(m[k]['wt2']['quant_ppl']) for k in ('welq300', 'welq280', 'welq250', 'v146')}
    mono_wt2_ppl = bool(wt2ppl['welq300'] < wt2ppl['welq280'] < wt2ppl['welq250'] < wt2ppl['v146'])
    ladder = bool(mono and mono_med and mono_top1 and mono_wt2_ppl)
    bytes_ok = all(m[k]['checkpoint_text_bytes'] <= C.CEIL[t] for k, t in
                   (('welq250', '2.50'), ('welq280', '2.80'), ('welq300', '3.00')))
    margin_250 = (int(m['sc260']['checkpoint_text_bytes']) - int(m['welq250']['checkpoint_text_bytes'])) / 2**30
    margin_312 = (int(m['sc312']['checkpoint_text_bytes']) - int(m['welq300']['checkpoint_text_bytes'])) / 2**30
    margin_ab = (int(m['ab302']['checkpoint_text_bytes']) - int(m['welq300']['checkpoint_text_bytes'])) / 2**30
    margin_ok = bool(margin_250 >= 0.8 and margin_312 >= 1.0 and margin_ab >= 1.0)
    rec = dict(kind='compare159', models={k: dict(label=k, kind=v['model_kind'],
                bytes=v['checkpoint_text_bytes'], overall=v['overall'], wt2=v['wt2'],
                per_domain=v['per_domain']) for k, v in m.items()},
               vs_sc312=dict(metrics=c312, per_domain=per312, pass_=pass312),
               vs_ab302=dict(metrics=cab, per_domain=perab, pass_=passab),
               vs_sc260=dict(metrics=c250, per_domain=per250, pass_=pass250),
               monotonic_kl=kl, monotonic_pass=ladder, monotonic_mean_kl=mono,
               monotonic_median=mono_med, monotonic_top1=mono_top1, monotonic_top1_values=top1,
               monotonic_wt2_ppl=mono_wt2_ppl, monotonic_wt2_ppl_values=wt2ppl,
               byte_margin_gib=dict(welq250_vs_sc260=margin_250, welq300_vs_sc312=margin_312,
                                    welq300_vs_ab302=margin_ab),
               bytes_ok=bytes_ok,
               quality_pass=bool(pass312 and passab and pass250 and ladder and bytes_ok and margin_ok),
               gate_300_beats_both=bool(pass312 and passab),
               gate_250_beats_sc260=bool(pass250),
               gate_ladder=ladder, gate_bytes=bool(bytes_ok and margin_ok))
    C.append(out, rec)
    print('COMPARE159', json.dumps(dict(quality_pass=rec['quality_pass'],
          gate_300_beats_both=rec['gate_300_beats_both'], gate_250_beats_sc260=rec['gate_250_beats_sc260'],
          gate_ladder=ladder, kl=kl, c312={k: c312[k] for k in ('mean_kl_win','median_kl_win','p90_kl_win','top1_win','wt2_median_kl_win','dom_kl_wins','bytes_win')},
          cab={k: cab[k] for k in ('mean_kl_win','median_kl_win','p90_kl_win','top1_win','wt2_median_kl_win','dom_kl_wins','bytes_win')},
          c250={k: c250[k] for k in ('mean_kl_win','median_kl_win','top1_win','wt2_ppl_win','dom_kl_wins','bytes_win')}), sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
