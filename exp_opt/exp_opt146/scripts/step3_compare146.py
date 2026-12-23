"""exp146 Step 3: WELQ v146 vs abliter8 2.18bpw head-to-head + integrity/byte gates."""
from __future__ import annotations
import os, sys, json, math
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt146/scripts')]
import numpy as np
import common146 as C


def load_one(path, kind):
    recs = [json.loads(l) for l in open(path) if l.strip()]
    r = [x for x in recs if x.get('kind') == kind]
    assert r, (path, kind)
    return r[-1]


def main():
    out = C.RES / 'step3_compare146.jsonl'
    if out.exists(): out.unlink()
    welq = load_one(C.RES / 'step1_eval146.jsonl', 'eval_welq146')
    abl = load_one(C.RES / 'step2_eval_abliter8_146.jsonl', 'eval_abliter8_146')
    summ = load_one(C.RES / 'step1_integrity146.jsonl', 'integrity_summary146')
    bud = C.load_abliter8_budgets()
    wo, ao = welq['overall'], abl['overall']
    ww, aw = welq['wt2'], abl['wt2']
    wd = {d['domain']: d for d in welq['per_domain']}
    ad = {d['domain']: d for d in abl['per_domain']}
    doms = sorted(set(wd) & set(ad))
    dom_wins = sum(1 for d in doms if wd[d]['mean_kl'] < ad[d]['mean_kl'])
    per_dom = []
    for d in doms:
        per_dom.append(dict(domain=d, tokens=wd[d]['tokens'], welq_kl=wd[d]['mean_kl'],
                            abl_kl=ad[d]['mean_kl'], delta_kl=wd[d]['mean_kl'] - ad[d]['mean_kl'],
                            welq_median_kl=wd[d]['median_kl'], abl_median_kl=ad[d]['median_kl'],
                            welq_top1=wd[d]['top1_pct'], abl_top1=ad[d]['top1_pct'],
                            welq_ppl=wd[d]['quant_ppl'], abl_ppl=ad[d]['quant_ppl'],
                            welq_win=bool(wd[d]['mean_kl'] < ad[d]['mean_kl'])))
    metrics = dict(
        mean_kl_welq=wo['mean_kl'], mean_kl_abl=ao['mean_kl'], mean_kl_beats=bool(wo['mean_kl'] < ao['mean_kl']),
        median_kl_welq=wo['median_kl'], median_kl_abl=ao['median_kl'], median_kl_beats=bool(wo['median_kl'] < ao['median_kl']),
        top1_welq=wo['top1_pct'], top1_abl=ao['top1_pct'], top1_beats=bool(wo['top1_pct'] > ao['top1_pct']),
        ppl_welq=wo['quant_ppl'], ppl_abl=ao['quant_ppl'], ppl_beats=bool(wo['quant_ppl'] < ao['quant_ppl']),
        wt2_median_kl_welq=ww['median_kl'], wt2_median_kl_abl=aw['median_kl'],
        wt2_median_kl_beats=bool(ww['median_kl'] < aw['median_kl']),
        wt2_ppl_welq=ww['quant_ppl'], wt2_ppl_abl=aw['quant_ppl'],
        wt2_ppl_beats=bool(ww['quant_ppl'] < aw['quant_ppl']),
        wt2_mean_kl_welq=ww['mean_kl'], wt2_mean_kl_abl=aw['mean_kl'],
        dom_kl_wins=dom_wins, dom_total=len(doms),
    )
    required = [metrics[k] for k in ('mean_kl_beats','median_kl_beats','top1_beats','wt2_median_kl_beats','wt2_ppl_beats')]
    quality_pass = bool(all(required) and dom_wins >= len(doms) * 2 // 3 + 1)
    byte_checks = dict(
        embed_ok=bool(summ['embed_bytes'] <= bud['embed']),
        lm_ok=bool(summ['lm_head_bytes'] <= bud['lm_head']),
        final_ok=bool(summ['final_bytes'] <= bud['final']),
        layers_ok=bool(summ['total_layer_bytes'] <= bud['text_layers']),
        total_text_ok=bool(summ['total_text_bytes'] <= bud['text_total_excl_vision_mtp']),
    )
    C.append(out, dict(kind='compare146', welq=welq['overall'], abliter8=abl['overall'],
                       welq_wt2=welq['wt2'], abliter8_wt2=abl['wt2'], per_domain=per_dom,
                       metrics=metrics, quality_pass=quality_pass))
    C.append(out, dict(kind='gates_quality_bytes146', quality_pass=quality_pass,
                       quality_metrics=metrics, byte_checks=byte_checks,
                       byte_pass=bool(all(byte_checks.values())),
                       integrity=dict(bit_error_all_zero=summ['all_bit_error_zero'],
                                      repack_equal_all=summ['repack_equal_all'],
                                      zero_pickle=summ['zero_pickle'],
                                      total_repack_checks=summ['total_repack_checks'])))
    print('COMPARE146 quality_pass', quality_pass, 'dom_wins', dom_wins, '/', len(doms),
          json.dumps(metrics, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
