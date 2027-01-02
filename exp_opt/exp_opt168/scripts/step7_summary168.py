"""exp168 aggregate gate summary from results/*.jsonl -> results/gates168.json."""
from __future__ import annotations
import os, sys, json, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import common168 as C


def load(name):
    p = C.RES / name
    if not p.exists(): return []
    txt = p.read_text().strip()
    if not txt: return []
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, list) else [obj]
    except Exception:
        return [json.loads(l) for l in txt.splitlines() if l.strip()]


def kind(rows, k):
    return [r for r in rows if r.get('kind') == k]


def main():
    res = {}
    # integrity / checkpoint
    integ = load('step1_integrity168.jsonl')
    di = {r['tier']: r for r in kind(integ, 'integrity168')}
    res['integrity'] = {t: {k: di[t][k] for k in ('layers_ok', 'expert_pairs', 'dead_experts',
                                                  'total_text_bytes', 'total_with_vision_bytes',
                                                  'sha256_verified', 'sha256sums_entries',
                                                  'bit_error_max', 'pass_')} for t in C.TIERS if t in di}
    res['quant_gates'] = dict(integrity_all=all(v['pass_'] for v in res['integrity'].values()) and len(res['integrity']) == 2,
                              bytes_under_ceilings=bool(di['2.25']['total_text_bytes'] < C.Q2K_BYTES and
                                                        di['3.00']['total_text_bytes'] < C.Q3KS_BYTES))
    # stage3
    st = {t: load(f'step3_stage168_{t}.jsonl') for t in C.TIERS}
    res['stage3'] = {}
    for t in C.TIERS:
        fn = [r for r in st[t] if r.get('kind') == 'stage3_final_norm']
        lm = [r for r in st[t] if r.get('kind') == 'stage3_lm_scales']
        res['stage3'][t] = dict(final_norm_accepted=bool(fn and fn[-1]['accepted']),
                                chosen_alpha=(fn[-1].get('chosen_alpha') if fn else None),
                                lm_scales_accepted=bool(lm and lm[-1]['accepted']),
                                no_bak=not list(C.CKPT[t].glob('*.bak')))
    res['stage3']['pass_all'] = all(v['no_bak'] for v in res['stage3'].values() if isinstance(v, dict)) if False else all(
        res['stage3'][t]['no_bak'] for t in C.TIERS)
    # quality eval
    q = {}
    q['2.25'] = load('step2_eval168_2.25.jsonl')
    q['3.00'] = load('step2_eval168_3.00.jsonl')
    comp_rows = load('step2_eval168.jsonl')
    comps = {}
    for r in comp_rows:
        if r.get('kind') == 'eval168_comp':
            comps[r['label']] = r
    # exl3 may be appended to step2_eval168.jsonl by script default
    for r in comp_rows:
        if r.get('kind') == 'eval168_comp' and r['label'].startswith('exl3'):
            comps[r['label']] = r
    def summ(r):
        if not r: return None
        o = r['eval_overall']; w = r['wt2']
        return dict(mean_kl=o['mean_kl'], median_kl=o['median_kl'], p90_kl=o['p90_kl'],
                    top1_pct=o['top1_pct'], quant_ppl=o['quant_ppl'], delta_ppl_pct=o['delta_ppl_pct'],
                    wt2_mean_kl=w['mean_kl'], wt2_median_kl=w['median_kl'], wt2_top1_pct=w['top1_pct'],
                    wt2_quant_ppl=w['quant_ppl'], wt2_delta_ppl_pct=w['delta_ppl_pct'])
    res['quality'] = {t: summ(q[t][-1]) for t in C.TIERS if q[t]}
    res['competitors'] = {k: summ(v) for k, v in comps.items()}
    res['quality']['strict_ladder'] = {}
    if '2.25' in res['quality'] and '3.00' in res['quality']:
        a, b = res['quality']['2.25'], res['quality']['3.00']
        res['quality']['strict_ladder'] = dict(
            mean_kl=b['mean_kl'] < a['mean_kl'], median_kl=b['median_kl'] < a['median_kl'],
            p90_kl=b['p90_kl'] < a['p90_kl'], top1_pct=b['top1_pct'] > a['top1_pct'],
            quant_ppl=b['quant_ppl'] < a['quant_ppl'],
            wt2_mean_kl=b['wt2_mean_kl'] < a['wt2_mean_kl'],
            wt2_median_kl=b['wt2_median_kl'] < a['wt2_median_kl'],
            wt2_top1_pct=b['wt2_top1_pct'] > a['wt2_top1_pct'],
            wt2_quant_ppl=b['wt2_quant_ppl'] < a['wt2_quant_ppl'])
    # quality comparison gates (strict ladder + equal/larger GGUF metrics)
    qg = dict(strict_ladder=all(res['quality']['strict_ladder'].values()))
    for tier, labels in (('2.25', ('gguf_Q2_K', 'gguf_Q3_K_S', 'gguf_IQ3_S')),
                         ('3.00', ('gguf_Q2_K', 'gguf_Q3_K_S', 'gguf_IQ3_S'))):
        if tier not in res['quality']: continue
        w = res['quality'][tier]; out = {}
        for lab in labels:
            c = res['competitors'].get(lab)
            if not c: continue
            checks = dict(mean_kl=w['mean_kl'] < c['mean_kl'],
                          median_kl=w['median_kl'] < c['median_kl'],
                          top1_pct=w['top1_pct'] > c['top1_pct'],
                          wt2_quant_ppl=w['wt2_quant_ppl'] < c['wt2_quant_ppl'],
                          wt2_median_kl=w['wt2_median_kl'] < c['wt2_median_kl'])
            out[lab] = dict(metrics=checks, pass_=all(checks.values()))
        qg[tier] = out
    qg['gguf_all_pass'] = bool(qg.get('2.25') and qg.get('3.00') and
                               all(v['pass_'] for t in ('2.25', '3.00') for v in qg[t].values()))
    if 'exl3_4.0' in res['competitors'] and '3.00' in res['quality']:
        total3 = int(json.loads((C.CKPT['3.00'] / 'checkpoint_meta.json').read_text())['total_with_vision_bytes'])
        exl_total = 20_093_191_916
        diff = exl_total - total3
        w = res['quality']['3.00']; c = res['competitors']['exl3_4.0']
        qg['exl3'] = dict(exl3_total_bytes=exl_total, welq300_total_bytes=total3,
                          bytes_smaller=diff, gib_smaller=diff / 2**30,
                          welq_wins_mean_kl=w['mean_kl'] < c['mean_kl'],
                          welq_wins_median_kl=w['median_kl'] < c['median_kl'],
                          welq_wins_top1=w['top1_pct'] > c['top1_pct'],
                          welq_wins_wt2_ppl=w['wt2_quant_ppl'] < c['wt2_quant_ppl'])
    qg['pass_all'] = bool(qg['strict_ladder'] and qg['gguf_all_pass'])
    res['quality_gates'] = qg
    # engine gates
    res['engine'] = {}
    for t in C.TIERS:
        par = load(f'step4_parity168_{t}.jsonl')
        los = load(f'step4_lossless168_{t}.jsonl')
        mc = load(f'step4_mc168_{t}.jsonl')
        vis = load(f'step4_vision168_{t}.jsonl')
        gr = load(f'step4_grammar168_{t}.jsonl')
        live = load(f'step4_live168_{t}.jsonl')
        cli = load(f'step4_cli168_{t}.jsonl')
        bench = load(f'step4_bench168_{t}.jsonl')
        niah = load(f'step4_niah168_{t}.jsonl')
        d = {}
        d['parity'] = dict(pass_min_cos=bool(par and par[-1].get('pass_min_cos')),
                           min_cos=par[-1].get('min_cos') if par else None,
                           max_abs=par[-1].get('max_abs_max') if par else None,
                           argmax=f"{par[-1].get('argmax_match')}/{par[-1].get('argmax_total')}" if par else None)
        gve = kind(los, 'gve168')
        d['graph_vs_eager'] = dict(max_abs_diff=(gve[-1]['max_abs_diff'] if gve else None),
                                   exact=(gve[-1]['exact_equal'] if gve else False))
        lp = {}
        for m in ('auto', 'mtp', 'lookup'):
            rr = [r for r in kind(los, 'lossless168') if r['mode'] == m]
            lp[m] = dict(match=sum(r['match'] for r in rr), total=sum(r['total'] for r in rr),
                         pass_all=all(r['pass_all'] for r in rr),
                         per_prompt_128=all(x['pass_exact'] and x['match'] == 128 for r in rr for x in r['per_prompt']))
        d['lossless'] = dict(modes=lp, pass_all=all(v['pass_all'] for v in lp.values()) and len(lp) == 3)
        mr = [r for r in mc if r.get('kind') == 'mc168']
        d['mc'] = dict(modes={r['mode']: dict(tv=r['tv'], noise=r['expected_tv_noise'], support=r['support'],
                                             pass_tv=r['pass_tv']) for r in mr},
                       pass_all=bool(mr and all(r['pass_tv'] for r in mr)))
        vr = kind(vis, 'vision168')
        d['vision'] = dict(idle_delta_bytes=vr[-1]['idle_delta_bytes'] if vr else None,
                           after_encode_delta_bytes=vr[-1]['after_encode_delta_bytes'] if vr else None,
                           min_feature_cos=vr[-1]['min_feature_cos'] if vr else None,
                           max_abs_bf16=vr[-1]['max_abs_bf16'] if vr else None,
                           pass_all=bool(vr and vr[-1]['pass_idle'] and vr[-1]['pass_cos']))
        gv = kind(gr, 'grammar168_validity'); gp = kind(gr, 'grammar168_parity')
        d['grammar'] = dict(validity=bool(gv and gv[-1]['pass_']),
                            parity=bool(gp and gp[-1]['pass_parity']),
                            speedup=bool(gp and gp[-1]['pass_speed']),
                            auto_speedup_vs_k0=(gp[-1]['modes']['auto']['speedup_vs_k0'] if gp else None),
                            parity_tokens={m: (gp[-1]['modes'][m]['match'], gp[-1]['modes'][m]['ref_tokens'])
                                           for m in (gp[-1]['modes'] if gp else {})},
                            pass_all=bool(gv and gp and gv[-1]['pass_'] and gp[-1]['pass_parity'] and gp[-1]['pass_speed']))
        d['live'] = dict(pass_all=bool(any(r.get('kind') == 'live168_summary' and r.get('pass_all') for r in live)),
                         tests={r['test']: r.get('pass_') for r in kind(live, 'live168')},
                         peak_used_gib=(kind(live, 'live168_summary')[-1]['peak_used_gib'] if kind(live, 'live168_summary') else None))
        d['cli'] = dict(pass_all=bool(any(r.get('kind') == 'cli168_summary' and r.get('pass_all') for r in cli)))
        bc = kind(bench, 'bench168_ctx'); bs = kind(bench, 'bench168_speedup'); bsum = kind(bench, 'bench168_summary')
        d['bench'] = dict(ctx={int(r['ctx']): dict(prefill_tok_s=r['prefill_tok_s'], decode_tok_s=r['decode_tok_s'])
                               for r in bc},
                          peak_reserved_gib=(bsum[-1]['max_peak_reserved_gib'] if bsum else None),
                          rss_gib=(bsum[-1]['max_rss_gib'] if bsum else None),
                          t3_zero=(bsum[-1]['t3_zero'] if bsum else None),
                          speedups={f"{r['condition']}:{r['domain']}": r['ratio'] for r in bs},
                          speedup_all=bool(bs and all(r['pass_'] for r in bs)),
                          pass_all=bool(bsum and bsum[-1]['pass_all']))
        nr = kind(niah, 'niah168')
        d['niah'] = dict(trials={f"{r['ctx']}:d{r['depth']}": dict(pass_=r['pass_'], prefill_tok_s=r['prefill_tok_s'],
                                                                   peak=r['peak_reserved_gib'], text=r['generated_text'][:40])
                                for r in nr},
                         pass_all=bool(nr and all(r['pass_'] for r in nr) and {int(r['ctx']) for r in nr} >= {32768, 65536}))
        d['pass_all'] = bool(d['parity']['pass_min_cos'] and d['graph_vs_eager']['exact'] and
                             d['lossless']['pass_all'] and d['mc']['pass_all'] and d['vision']['pass_all'] and
                             d['grammar']['pass_all'] and d['live']['pass_all'] and d['cli']['pass_all'] and
                             d['bench']['pass_all'] and d['niah']['pass_all'])
        res['engine'][t] = d
    # audits
    ka = load('step5_kernel_audit168.jsonl')
    kg = kind(ka, 'resource_global_summary149')
    sa = load('step5_source_audit168.jsonl')
    pr = load('step4_protected168.jsonl')
    res['audits'] = dict(kernel_audit=dict(n_functions=kg[-1]['n_functions'] if kg else None,
                                           zero_spills_priv=kg[-1]['zero_spills_priv'] if kg else False,
                                           pass_=bool(kg and kg[-1]['zero_spills_priv'])),
                         source_audit=(sa[-1] if sa else None),
                         protected=dict(pass_all=bool(kind(pr, 'protected168_summary') and
                                                      kind(pr, 'protected168_summary')[-1]['pass_all'])))
    cl = load('step6_cleanup168.jsonl')
    cs = kind(cl, 'cleanup168_summary')
    res['cleanup'] = cs[-1] if cs else None
    # pytest log marker (written by run command)
    ptxt = ''
    pp = C.RES / 'step6_pytest168.log'
    if pp.exists(): ptxt = pp.read_text()[-2000:]
    import re
    m = re.search(r'(\d+) passed', ptxt)
    mf = re.search(r'(\d+) failed', ptxt)
    res['pytest'] = dict(passed=int(m.group(1)) if m else None,
                         failed=int(mf.group(1)) if mf else 0,
                         pass_=bool(m and (not mf or int(mf.group(1)) == 0)))
    res['structural_pass'] = bool(res['quant_gates']['integrity_all'] and res['quant_gates']['bytes_under_ceilings'] and
                                  res['stage3']['pass_all'] and all(res['engine'][t]['pass_all'] for t in C.TIERS) and
                                  res['audits']['kernel_audit']['pass_'] and
                                  (res['audits']['source_audit'] or {}).get('ok') and
                                  res['audits']['protected']['pass_all'] and res['pytest']['pass_'])
    res['overall_pass'] = bool(res['structural_pass'] and res['quality_gates']['pass_all'])
    outp = C.RES / 'gates168.json'
    outp.write_text(json.dumps(res, indent=2, sort_keys=True, default=str))
    print(json.dumps(dict(overall_pass=res['overall_pass'], structural_pass=res['structural_pass'],
                          quality_gates=res['quality_gates'],
                          quant=res['quant_gates'], stage3=res['stage3'],
                          audit=res['audits'], pytest=res['pytest'],
                          engine={t: {k: v for k, v in res['engine'][t].items() if k != 'bench'} for t in C.TIERS}),
                     indent=1, default=str))


if __name__ == '__main__':
    main()
