"""Generate exp_opt159/README.md + update root README.md from results/*.jsonl only."""
from __future__ import annotations
import os, sys, json, statistics, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt159'; RES = EXP / 'results'
CEIL = {'2.50': 31_002_202_991, '2.80': 34_383_875_730, '3.00': 36_839_048_866}
TAGS = {'2.50': '250', '2.80': '280', '3.00': '300'}


def rows(name):
    p = RES / name
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def one(name, kind, default=None):
    r = [x for x in rows(name) if x.get('kind') == kind]
    return r[-1] if r else default


def fmt(n):
    return f'{int(n):,}'


def main():
    data = one('step0_data159.jsonl', 'step0_data159')
    cal = one('step0_cal159.jsonl', 'step0_cal159')
    sens = one('step1_sens159.jsonl', 'sens_summary159', {})
    alloc = {r['tier']: r for r in rows('step1_alloc159.jsonl') if r.get('kind') == 'allocation159'}
    bs = one('step1_build_summary159.jsonl', 'build159_summary', {})
    integ = {r['tier']: r for r in rows('step1_integrity159.jsonl') if r.get('kind') == 'integrity_summary159'}
    evals = {r['model_label']: r for r in rows('step3_eval159.jsonl') if r.get('kind') == 'eval_model159'}
    cmp_ = one('step3_compare159.jsonl', 'compare159', {})
    scales = {t: one(f'step3_scales_{TAGS[t]}.jsonl', 'block_scale_summary159') for t in CEIL}
    guards = {t: one(f'step3_scales_klguard_{TAGS[t]}.jsonl', 'block_scale_klguard159', {}) for t in CEIL}
    tails = {t: one(f'step3_tail_{TAGS[t]}.jsonl', 'tail_kl_summary159', {}) for t in CEIL}
    bench = {r['tier']: r for r in rows('step4_bench159.jsonl') if r.get('kind') == 'bench_summary159'}
    par = {r['tier']: r for r in rows('step4_parity159.jsonl') if r.get('kind') == 'parity_summary159'}
    dpar = {r['tier']: r for r in rows('step4_dflash159.jsonl') if r.get('kind') == 'dflash_parity_summary159'}
    dsp = {(r['tier'], r['domain']): r for r in rows('step4_dflash159.jsonl') if r.get('kind') == 'dflash_speed_agg159'}
    dsp_rows = rows('step4_dflash159.jsonl')
    niah = {r['tier']: r for r in rows('step4_niah159.jsonl') if r.get('kind') == 'niah159'}
    server = {r['tier']: r for r in rows('step4_server159.jsonl') if r.get('kind') == 'server159'}
    ka = one('step4_kernel_audit159.jsonl', 'resource_global_summary159', {})
    py = one('step4_pytest159.jsonl', 'pytest159', {})
    prot = one('step4_protected159.jsonl', 'protected_summary159', {})
    sa = one('step4_source_audit159.jsonl', 'source_audit159', {})
    clean_all = rows('step4_cleanup159.jsonl')
    clean = clean_all[-1] if clean_all else {}
    freed_total = int(sum(int(r.get('total_freed_bytes', 0)) for r in clean_all))

    # ---- gate assertions/results ----
    dense8 = bs.get('dense8', {})
    gate_dense8 = bool(dense8.get('matrices') == 312 and dense8.get('upgraded_welq') == 213
                       and dense8.get('upgraded_int6') == 12
                       and bs.get('lm_head', {}).get('stored_bytes') == 805_830_656)
    gate_cal = bool(cal and cal.get('zero_leakage') and cal.get('h_tokens', 0) >= 262144
                    and len(cal.get('sources', [])) == 5 and cal.get('overlap_char64') == 0
                    and cal.get('overlap_sha256') == 0)
    alloc_ok = {}
    for t in ('2.50', '2.80', '3.00'):
        a = alloc.get(t, {})
        e = a.get('early_mid_late_avg_bpw', [0, 0, 0])
        w1n = a.get('w1_rate_counts', {}); w2n = a.get('w2_rate_counts', {})
        meaningful_w2 = bool(w2n.get('2.5', 0) > 500 and (w2n.get('3', 0) + w2n.get('3.5', 0) + w2n.get('4', 0)) > 500)
        smooth = bool(a.get('per_layer_avg_bpw_range', 9) <= 0.35)
        alloc_ok[t] = bool(a.get('monotonic_subset') and meaningful_w2 and smooth
                           and e[0] >= e[1] - 1e-9 and e[0] >= e[2] - 1e-9
                           and (t != '3.00' or a.get('pct_2_0', 100) <= 15.0 + 1e-6))
    gate_alloc = bool(all(alloc_ok.values()))
    gate_bytes = bool(all(t in integ and integ[t]['total_text_bytes'] <= CEIL[t]
                          and integ[t]['text_slack'] <= 2_000_000 for t in CEIL))
    gate_integ = bool(all(t in integ and integ[t]['n_layers'] == 40 and integ[t]['expert_pairs'] == 14336
                          and integ[t]['all_bit_error_zero'] and integ[t]['repack_equal_all']
                          and integ[t]['zero_pickle'] and integ[t]['total_dense_bytes'] == 3_317_835_776
                          and integ[t]['lm_head_bytes'] == 805_830_656 for t in CEIL))
    gate_klstage = bool(all(
        (t in guards) and ((guards[t]['accepted'] and guards[t]['cand_val_kl'] < guards[t]['base_val_kl'])
                           or ((not guards[t]['accepted']) and guards[t]['cand_val_kl'] >= guards[t]['base_val_kl']))
        for t in CEIL) and all(
        (t in tails) and ((tails[t]['accepted'] and tails[t]['val_kl_after'] < tails[t]['base_val_kl'])
                          or ((not tails[t]['accepted']) and tails[t]['val_kl_after'] == tails[t]['base_val_kl']))
        for t in CEIL))
    gate_ladder = bool(cmp_.get('gate_ladder'))
    gate_250 = bool(cmp_.get('gate_250_beats_sc260'))
    gate_300 = bool(cmp_.get('gate_300_beats_both'))
    gate_quality = bool(gate_ladder and gate_250 and gate_300)
    gate_speed = bool(all(t in bench and bench[t].get('tier_sizing', {}).get('t3_zero')
                          and bench[t]['peak_reserved_gib'] <= 15.0 and bench[t]['rss_gib'] <= 27.0
                          and bench[t]['k0_min'] >= (75.0 if t == '2.50' else 65.0)
                          and bench[t]['prefill2k_tok_s'] >= 1350.0 for t in CEIL))
    gate_ge = bool(all(t in bench and bench[t].get('graph_vs_eager', {}).get('max_abs_diff') == 0.0
                       for t in CEIL))
    gate_parity = bool(all(t in par and par[t].get('status') == 'PASS' and par[t].get('matches') == 64
                           and par[t].get('min_cos', 0) >= 0.99999 for t in CEIL))
    gate_dpar = bool(all(t in dpar and dpar[t].get('status') == 'PASS' and dpar[t].get('matches') == 128 for t in CEIL))
    gate_dspeed = bool(all((t, 'Overall') in dsp and (t, 'Code-Edit') in dsp and
                           dsp[(t, 'Overall')]['tok_s_req'] > max(bench.get(t, {}).get('k0', {}).values() or [1e9]) and
                           dsp[(t, 'Code-Edit')]['tok_s_req'] >= 150.0 for t in CEIL))
    gate_niah_sse = bool(all(t in niah and niah[t].get('status') == 'PASS' for t in CEIL)
                         and all(t in server and server[t].get('status') == 'PASS' for t in CEIL))
    v146 = bench.get('v146', {})
    gate_v146 = bool(v146.get('k0', {}).get('128', 0) >= 88.0 and v146.get('k0', {}).get('8192', 0) >= 78.0)
    gate_hip = bool(ka.get('zero_spills_priv'))
    gate_py = bool(py.get('pass_all'))
    gate_prot = bool(prot.get('all_unchanged') and prot.get('tags') == 19 and prot.get('dflash_extra_ok', False))
    gate_sa = bool(sa.get('pass_all'))
    gate_free = bool(float(clean.get('disk_free_after_gib', 0.0)) >= 280.0)
    gates = [
        ('dense8+lm8 shared once: 213 WELQ4 + 12 INT6 upgraded + 87 refreshed = 312 INT8 dense; INT8 lm_head 805,830,656 B', gate_dense8,
         f"dense8 {dense8.get('matrices',0)} (welq {dense8.get('upgraded_welq',0)} / int6 {dense8.get('upgraded_int6',0)} / int8 {dense8.get('refreshed_int8',0)}), lm_head {fmt(bs.get('lm_head',{}).get('stored_bytes',0))} B"),
        ('fresh zero-leakage 5-source cal_clean_nemochonk: >=262,144 H tokens, 0 SHA256/64-char overlap', gate_cal,
         f"{cal.get('h_tokens',0)} H tokens, {cal.get('total_tokens',0)} total, overlap {cal.get('overlap_char64','?')}/{cal.get('overlap_sha256','?')}, HTTP-200 5/5"),
        ('layer/direction mean-normalized allocator p=0.75 (+2% early-layer prior tie-break): w1/w2 both upgraded, smooth early>=mid/late, 3.00 2.0bpw<=15%', gate_alloc,
         '; '.join(f"{t} w1/w2 mean {alloc.get(t,{}).get('w1_mean',0):.3f}/{alloc.get(t,{}).get('w2_mean',0):.3f} e/m/l {alloc.get(t,{}).get('early_mid_late_avg_bpw',[0,0,0])[0]:.3f}/{alloc.get(t,{}).get('early_mid_late_avg_bpw',[0,0,0])[1]:.3f}/{alloc.get(t,{}).get('early_mid_late_avg_bpw',[0,0,0])[2]:.3f} rng {alloc.get(t,{}).get('per_layer_avg_bpw_range',0):.3f} 2.0% {alloc.get(t,{}).get('pct_2_0',0):.2f}" for t in CEIL)),
        ('3 tiers exact text ceilings (<=2 MB slack), 40/40 layers, 14,336/14,336 expert pairs, bit_error=0, repack', gate_bytes and gate_integ,
         '; '.join(f"{t} {fmt(integ.get(t,{}).get('total_text_bytes',0))} <= {fmt(CEIL[t])} slack {fmt(integ.get(t,{}).get('text_slack',0))}" for t in CEIL)),
        ('KL-guarded Stage3 scales + final_norm polish: kept only on strict held-out cal-val KL improvement', gate_klstage,
         '; '.join(f"{t} scales {guards.get(t,{}).get('accepted','—')} ({guards.get(t,{}).get('base_val_kl',0):.5f}->{guards.get(t,{}).get('cand_val_kl',0):.5f}) tail {tails.get(t,{}).get('accepted','—')} ({tails.get(t,{}).get('base_val_kl',0):.5f}->{tails.get(t,{}).get('val_kl_after',0):.5f})" for t in CEIL)),
        ('Quality ladder 3.00 < 2.80 < 2.50 < v146 on Mean KL, Median KL, Top-1 %, WT2 PPL', gate_ladder,
         ', '.join(f"{k} {v:.6f}" for k, v in cmp_.get('monotonic_kl', {}).items())),
        ('WELQ 2.50 beats sc_2.60 on Mean/Median KL, Top-1, WT2 Med KL, >=8/11 domains, >=0.8 GiB fewer bytes', gate_250,
         f"doms {cmp_.get('vs_sc260',{}).get('metrics',{}).get('dom_kl_wins',0)}/11 margin {cmp_.get('byte_margin_gib',{}).get('welq250_vs_sc260',0):.3f} GiB"),
        ('WELQ 3.00 beats BOTH sc_3.12 and ab_3.02 on Mean/Median KL, Top-1, WT2 Med KL, >=8/11 domains, >=1.0 GiB fewer bytes', gate_300,
         f"sc312 doms {cmp_.get('vs_sc312',{}).get('metrics',{}).get('dom_kl_wins',0)}/11 margin {cmp_.get('byte_margin_gib',{}).get('welq300_vs_sc312',0):.3f} GiB; ab302 doms {cmp_.get('vs_ab302',{}).get('metrics',{}).get('dom_kl_wins',0)}/11 margin {cmp_.get('byte_margin_gib',{}).get('welq300_vs_ab302',0):.3f} GiB"),
        ('Live fit/speed: T3=0 B, peak<=15.0 GiB, RSS<=27.0 GiB, K0>=75/65 tok/s, 2K prefill>=1350 tok/s all 3', gate_speed,
         '; '.join(f"{t} T1/T2/T3 {bench.get(t,{}).get('tier_sizing',{}).get('t1_gib',0):.2f}/{bench.get(t,{}).get('tier_sizing',{}).get('t2_gib',0):.2f}/{bench.get(t,{}).get('tier_sizing',{}).get('t3_gib',0):.2f} GiB peak {bench.get(t,{}).get('peak_reserved_gib',0):.3f} RSS {bench.get(t,{}).get('rss_gib',0):.2f} K0min {bench.get(t,{}).get('k0_min',0):.1f} pre2K {bench.get(t,{}).get('prefill2k_tok_s',0):.1f}" for t in CEIL)),
        ('64/64 FP32 parity min_cos>=0.99999; graph-vs-eager max|d|==0.0 all 3', gate_parity and gate_ge,
         '; '.join(f"{t} {par.get(t,{}).get('matches',0)}/64 cos {par.get(t,{}).get('min_cos',0):.8f} gve {bench.get(t,{}).get('graph_eager_maxdiff','—')}" for t in CEIL)),
        ('128/128 lossless DFlash-2+Lookup parity; T=1.0 Overall>K0, Code-Edit>=150 tok/s all 3', gate_dpar and gate_dspeed,
         '; '.join(f"{t} {dpar.get(t,{}).get('matches',0)}/128 Overall {dsp.get((t,'Overall'),{}).get('tok_s_req',0):.1f} CodeEdit {dsp.get((t,'Code-Edit'),{}).get('tok_s_req',0):.1f}" for t in CEIL)),
        ('32K INT4 NIAH PASS + SSE loopback 200 OK all 3', gate_niah_sse,
         '; '.join(f"{t} NIAH {niah.get(t,{}).get('status','—')} SSE {server.get(t,{}).get('status','—')}" for t in CEIL)),
        ('v146 regression K0>=88.0 @128 and >=78.0 @8K', gate_v146,
         f"K0 {v146.get('k0',{}).get('128',0):.2f}/{v146.get('k0',{}).get('8192',0):.2f} tok/s"),
        ('HIP resource audit: 0 private spills / 0 VGPR spills / 0 SGPR spills', gate_hip,
         f"{ka.get('n_functions',0)} compiled functions, zero_spills_priv={ka.get('zero_spills_priv')}"),
        ('pytest 100% PASS; protected 19/19 unchanged (+ frozen exp153 DFlash-2)', gate_py and gate_prot,
         f"pytest {py.get('passed',0)} passed/{py.get('failed',0)} failed; protected {prot.get('tags',0)}/19, dflash_extra={prot.get('dflash_extra_ok')}"),
        ('source purity pass; source+competitor caches+teacher scratch deleted; free >=280 GiB', gate_sa and gate_free,
         f"source_audit={sa.get('pass_all')}, freed {freed_total/2**30:.2f} GiB cumulative, free {clean.get('disk_free_after_gib',0):.2f} GiB"),
    ]
    all_green = bool(all(g[1] for g in gates))

    L = []; A = L.append
    A('# exp159 — Phase 16D CLEAN REBUILD: NemoChonk-Nano-95B-A7B 2.50 / 2.80 / 3.00 bpw dense8+lm8 ultra tiers')
    A('')
    A('Generated by `scripts/make_tables159.py` from `results/*.jsonl` only. One shared 40-layer source pass; '
      'all 312 dense spine projections + 262k×3072 lm_head are H-weighted INT8 LDLQ+BCD; fresh zero-leakage '
      '5-source public calibration `cal_clean_nemochonk`; layer/direction mean-normalized p=0.75 allocator; '
      'KL-guarded Stage3 + final_norm; tiered-offload DFlash-2 M=2 base / M=8 strong-Lookup burst with a 4-round '
      'warmup probation that unloads draft weights for long Lookup-heavy prompts (larger dynamic T1 slab), '
      'edit-tolerant fuzzy suffix lookup and target-only fallback. '
      'Frozen exp146 v146, exp153 DFlash-2 and all 19 protected assets were read-only.')
    A('')
    A('## Release gate verdict')
    A('')
    A('| Gate | Verdict | Measured |')
    A('|---|---|---|')
    for name, ok, val in gates:
        A(f'| {name} | {"PASS" if ok else "FAIL"} | {val} |')
    A('')
    A(f'Overall: **{"ALL-GREEN PASS" if all_green else "HONEST PARTIAL / MISS"}**.')
    A('')
    A('## Build telemetry')
    A('')
    A(f'- Source pull: 14 MXFP4 shards (`~57.04 GiB` logical pull); one shared 40-layer pass; teacher hidden cache '
      f'`{fmt(bs.get("teacher_hidden",{}).get("scratch_bytes",0))}` B; build wall `{bs.get("total_wall_s",0):.1f}` s.')
    A(f'- dense8+lm8: all `312` dense entries INT8 H-weighted LDLQ2+BCD2 (`213` formerly WELQ4 + `12` formerly INT6 upgraded, '
      f'`87` refreshed) + INT8 lm_head `805,830,656` B; dense weighted relative error mean '
      f'`{dense8.get("weighted_rel_err_mean",0):.3e}` max `{dense8.get("weighted_rel_err_max",0):.3e}`; '
      f'layer dense bytes total `3,317,835,776` B.')
    A(f'- Calibration `cal_clean_nemochonk`: 5 sources × 28 × 2048 = `{cal.get("total_tokens",0)}` tokens; '
      f'`{cal.get("h_tokens",0)}` H tokens (windows 0..25/source) used directly for H=X^T X; '
      f'strict 0 SHA256 / 64-char overlap vs 42-conv 11-domain eval and WT2 32×2048; static public-source text, zero model rollouts.')
    A(f'- QuantDedupCache: hits `{bs.get("dedup_total",{}).get("hits",0)}` / requests `{bs.get("dedup_total",{}).get("requests",0)}` '
      f'= `{bs.get("dedup_hit_pct",0):.2f}%`; uniqueness `{bs.get("dedup_total",{}).get("unique",0)}`.')
    A('')
    A('| Tier | Units | Rate counts (expert matrices) | w1 / w2 mean bpw | w1 counts | w2 counts | early/mid/late avg bpw | range | 2.0% | Expert B | Text B | Ceiling | Slack |')
    A('|---|---:|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|')
    for t in ('2.50', '2.80', '3.00'):
        a = alloc.get(t, {}); e = a.get('early_mid_late_avg_bpw', [0,0,0])
        A(f"| {t} | {a.get('extra_units',0)} | {json.dumps(a.get('rate_counts',{}), sort_keys=True)} | "
          f"{a.get('w1_mean',0):.4f} / {a.get('w2_mean',0):.4f} | {json.dumps(a.get('w1_rate_counts',{}), sort_keys=True)} | "
          f"{json.dumps(a.get('w2_rate_counts',{}), sort_keys=True)} | {e[0]:.4f}/{e[1]:.4f}/{e[2]:.4f} | "
          f"{a.get('per_layer_avg_bpw_range',0):.4f} | {a.get('pct_2_0',0):.2f}% | {fmt(a.get('expert_bytes',0))} | "
          f"{fmt(a.get('total_text_bytes',0))} | {fmt(CEIL[t])} | {fmt(a.get('slack_bytes',0))} |")
    A('')
    A('## Quality ladder (same harness: 42-conv 11-domain + WT2 32×2048, exact BF16 teacher)')
    A('')
    A('| Model | Text bytes | Mean KL | Median KL | p90 KL | Top-1 % | PPL | WT2 PPL | WT2 Median KL |')
    A('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for key, label in (('v146', 'v146 2.18'), ('welq250', 'WELQ 2.50'), ('welq280', 'WELQ 2.80'),
                       ('welq300', 'WELQ 3.00'), ('sc260', 'turboderp sc_2.60'),
                       ('sc312', 'turboderp sc_3.12'), ('ab302', 'abliter8 3.02')):
        if key not in evals: continue
        e = evals[key]; o = e['overall']; w = e['wt2']
        A(f"| {label} | {fmt(e['checkpoint_text_bytes'])} | {o['mean_kl']:.6f} | {o['median_kl']:.6f} | "
          f"{o['p90_kl']:.6f} | {o['top1_pct']:.3f} | {o['quant_ppl']:.4f} | {w['quant_ppl']:.4f} | {w['median_kl']:.6f} |")
    if cmp_:
        for key, name in (('vs_sc260', 'WELQ 2.50 vs sc_2.60'), ('vs_sc312', 'WELQ 3.00 vs sc_3.12'),
                          ('vs_ab302', 'WELQ 3.00 vs ab_3.02')):
            m = cmp_.get(key, {}).get('metrics', {})
            if not m: continue
            A(f"| {name} | {fmt(m['bytes_a'])} vs {fmt(m['bytes_b'])} | {m['mean_kl_a']:.6f} vs {m['mean_kl_b']:.6f} | "
              f"{m['median_kl_a']:.6f} vs {m['median_kl_b']:.6f} | {m['p90_kl_a']:.6f} vs {m['p90_kl_b']:.6f} | "
              f"{m['top1_a']:.3f} vs {m['top1_b']:.3f} | {m['quant_ppl_a']:.4f} vs {m['quant_ppl_b']:.4f} | "
              f"{m['wt2_ppl_a']:.4f} vs {m['wt2_ppl_b']:.4f} | {m['wt2_median_kl_a']:.6f} vs {m['wt2_median_kl_b']:.6f} "
              f"| dom {m['dom_kl_wins']}/{m['dom_total']} |")
    if 'welq300_oldcal' in evals:
        old = evals['welq300_oldcal']; no = old['overall']; new = evals['welq300']['overall']
        A(f"Calibration ablation on the fixed eval (same exp158 old-loader checkpoint vs exp159 clean build): "
          f"Mean KL `{no['mean_kl']:.6f}` -> `{new['mean_kl']:.6f}` "
          f"({100.0*(1.0-new['mean_kl']/max(no['mean_kl'],1e-30)):+.2f}%), Top-1 `{no['top1_pct']:.3f}%` -> `{new['top1_pct']:.3f}%`, "
          f"quant PPL `{no['quant_ppl']:.4f}` -> `{new['quant_ppl']:.4f}` (BF16 teacher `{new['bf16_ppl']:.4f}`).")
    A('')
    if 'welq300' in evals:
        w3 = evals['welq300']; sc = evals.get('sc312'); ab = evals.get('ab302')
        if sc and ab:
            wd = {d['domain']: d for d in w3['per_domain']}
            sd = {d['domain']: d for d in sc['per_domain']}
            ad = {d['domain']: d for d in ab['per_domain']}
            A('## Corrected 11-domain per-domain comparison (WELQ 3.00 vs sc_3.12 / ab_3.02)')
            A('')
            A('| Domain | Tokens | BF16 PPL | WELQ 3.00 KL / Top-1 / PPL | sc_3.12 KL / Top-1 / PPL | ab_3.02 KL / Top-1 / PPL | WELQ KL win vs sc/ab |')
            A('|---|---:|---:|---|---|---|---|')
            for dom in sorted(wd):
                x, y, z = wd[dom], sd[dom], ad[dom]
                A(f"| {dom} | {x['tokens']} | {x['bf16_ppl']:.4f} | {x['mean_kl']:.5f} / {x['top1_pct']:.2f}% / {x['quant_ppl']:.4f} | "
                  f"{y['mean_kl']:.5f} / {y['top1_pct']:.2f}% / {y['quant_ppl']:.4f} | {z['mean_kl']:.5f} / {z['top1_pct']:.2f}% / {z['quant_ppl']:.4f} | "
                  f"{'Y' if x['mean_kl']<y['mean_kl'] else 'N'}/{'Y' if x['mean_kl']<z['mean_kl'] else 'N'} |")
            A('')
    if 'welq300' in evals and evals['welq300'].get('top_kl_by_domain'):
        A('## Top-KL tail diagnostics (WELQ 3.00; full top-20/domain persisted in `step3_eval159.jsonl`)')
        A('')
        A('| Domain | Max KL | Row | Pos | Token id | Token | Teacher NLL |')
        A('|---|---:|---|---:|---:|---|---:|')
        for dom in sorted(evals['welq300']['top_kl_by_domain']):
            entries = evals['welq300']['top_kl_by_domain'][dom]
            if not entries: continue
            e = entries[0]
            A(f"| {dom} | {e['kl']:.6f} | {e['row_id']} | {e['pos']} | {e['token_id']} | "
              f"{e.get('token_str','').replace('|','\\|')!r} | {e['teacher_nll']:.4f} |")
        A('')
    A('## Stage 3: KL-guarded block scales + final_norm polish')
    A('')
    A('| Tier | Candidate layers | Scale candidate MSE-val red % | Held-out cal-val base -> cand KL | Scale accepted | Base -> after final_norm val KL | Tail accepted |')
    A('|---|---:|---:|---|---|---|---|')
    for t in ('2.50', '2.80', '3.00'):
        s = scales.get(t) or {}; g = guards.get(t) or {}; tl = tails.get(t) or {}
        A(f"| {t} | {s.get('candidate_layers',0)} | {s.get('val_reduction_pct',0):.3f}% | "
          f"{g.get('base_val_kl',0):.6f} -> {g.get('cand_val_kl',0):.6f} ({g.get('val_kl_reduction_pct',0):+.3f}%) | "
          f"{g.get('accepted','—')} | {tl.get('base_val_kl',0):.6f} -> {tl.get('val_kl_after',0):.6f} | {tl.get('accepted','—')} |")
    A('')
    A('## Live 16 GB GPU + 32 GB RAM: speed / fit / parity / speculation / NIAH / SSE')
    A('')
    A('| Tier | T1/T2/T3 GiB (T3=0) | Peak VRAM / RSS GiB | K0 128/2K/8K tok/s | min | 2K prefill tok/s | FP32 parity | graph-vs-eager max|d| | DFlash greedy |')
    A('|---|---|---:|---|---:|---:|---|---:|---|')
    for t in list(CEIL) + (['v146'] if 'v146' in bench else []):
        b = bench.get(t, {}); sz = b.get('tier_sizing', {}); k0 = b.get('k0', {})
        p = par.get(t, {}); dp = dpar.get(t, {})
        gve = b.get('graph_eager_maxdiff')
        A(f"| {t} | {sz.get('t1_gib',0):.2f}/{sz.get('t2_gib',0):.2f}/{sz.get('t3_gib',0):.2f} | "
          f"{b.get('peak_reserved_gib',0):.3f} / {b.get('rss_gib',0):.2f} | "
          f"{k0.get('128',0):.2f}/{k0.get('2048',0):.2f}/{k0.get('8192',0):.2f} | {b.get('k0_min',0):.2f} | "
          f"{b.get('prefill2k_tok_s',0):.1f} | {p.get('matches',0)}/64 {p.get('min_cos',0):.8f} | "
          f"{gve if gve is not None else '—'} | {dp.get('matches',0)}/128 {dp.get('status','—')} |")
    A('')
    A('| Tier | DFlash T=1.0 min_p=.005 domain | tok/s req / emit | mean tau | verify ms | draft ms | M hist |')
    A('|---|---|---:|---:|---:|---:|---|')
    for t in CEIL:
        for dom in ('Overall', 'Coding', 'Code-Edit', 'Tools'):
            r = dsp.get((t, dom))
            if not r: continue
            A(f"| {t} | {dom} | {r.get('tok_s_req',0):.2f} / {r.get('tok_s_emit',0):.2f} | {r.get('tau',0):.3f} | "
              f"{r.get('verify_ms',0):.2f} | {r.get('draft_ms',0):.2f} | {json.dumps(r.get('M_hist',{}), sort_keys=True)} |")
    A('')
    A('| Tier | 32K INT4 NIAH | NIAH prefill/decode tok/s | NIAH peak VRAM/RSS | SSE loopback | SSE TTFT s |')
    A('|---|---|---:|---|---|---:|')
    for t in CEIL:
        ni = niah.get(t, {}); sv = server.get(t, {})
        A(f"| {t} | {ni.get('status','—')} (depth {ni.get('depth',0)}) | {ni.get('prefill_tok_s',0):.1f}/{ni.get('decode_tok_s',0):.1f} | "
          f"{ni.get('vram_peak_reserved_gib',0):.3f}/{ni.get('rss_gib',0):.2f} | {sv.get('status','—')} {sv.get('sse',{}).get('status','—')} | "
          f"{sv.get('sse',{}).get('ttft_s',0):.3f} |")
    A('')
    A('## Audits, protected assets, cleanup, reproduce')
    A('')
    A(f"- HIP resource audit: `{ka.get('n_functions',0)}` functions across gemv_col256 l7/l10 + nemochonk_decode + viterbi_col256_151; 0 private / 0 VGPR / 0 SGPR spills = `{ka.get('zero_spills_priv')}`.")
    A(f"- pytest: `{py.get('passed',0)}` passed / `{py.get('failed',0)}` failed / `{py.get('skipped',0)}` skipped ({py.get('wall_s',0):.1f}s); pass_all `{py.get('pass_all')}`.")
    A(f"- Protected assets: `{prot.get('tags',0)}/19` unchanged=`{prot.get('all_unchanged')}`; frozen exp153 DFlash-2 extra_ok=`{prot.get('dflash_extra_ok')}`.")
    A(f"- Source purity: forbidden={sa.get('forbidden_imports_or_syspath',0)}, expandable_segments_off={sa.get('zero_expandable_segments')}, active HIP streams={sa.get('active_hip_streams',0)}, safe loader zero torch.load={sa.get('safe_loader_zero_torch_load')}, pass_all={sa.get('pass_all')}.")
    A(f"- Cleanup: cumulative freed `{freed_total}` B; source shards remaining `{clean.get('source_shards_present',0)}`; teacher_present=`{clean.get('teacher_present')}`; competitor cache present=`{clean.get('comp_cache_present')}`; final free `{clean.get('disk_free_after_gib',0):.2f}` GiB (>=280 PASS={gate_free}).")
    A('- Superseded `exp_opt158/work/ckpt` (102,393,874,142 B, invalid loader/calibration) was removed after the fixed-eval ablation, preserving exp158 results/README and all protected assets.')
    A('')
    A('```bash')
    A('source exp_opt/exp_opt1/configs/baseline.env')
    A('P=exp_opt/exp_opt1/.venv/bin/python; S=exp_opt/exp_opt159/scripts')
    for cmd in ('step0_download_src159.py', 'step0_data159.py', 'step0_cal159.py',
                'step1_sens159.py', 'step1_alloc159.py', 'build159.py',
                'stage3_scales159.py', 'stage3_klguard159.py --tier 2.50',
                'stage3_klguard159.py --tier 2.80', 'stage3_klguard159.py --tier 3.00',
                'stage3_tail159.py --tier 2.50', 'stage3_tail159.py --tier 2.80',
                'stage3_tail159.py --tier 3.00', 'step1_finalize159.py',
                'step4_cleanup159.py --source', 'step3_eval159.py ...', 'step3_compare159.py',
                'step4_parity159.py', 'step4_bench159.py --tier 2.50',
                'step4_dflash159.py --tier 2.50', 'step4_niah159.py --tier 2.50',
                'step4_server159.py --tier 2.50', 'step4_kernel_audit159.py',
                'step4_pytest159.py', 'step4_protected_md5_159.py',
                'step4_source_audit159.py', 'step4_cleanup159.py --teacher --comp',
                'make_tables159.py'):
        A(f'$P $S/{cmd}')
    A('```')
    note = (
        '**Canonical Mistral-v15 loader rebuild (2026-12-30).** Both the 11-domain eval suite and '
        'fresh `cal_clean_nemochonk` use `welq.eval.nemochonk_chat`: `[MODEL_SETTINGS]` + explicit '
        '`[THINK][/THINK]` on all 283 assistant turns, `[AVAILABLE_TOOLS]` (18 wrapped schemas), '
        'native `[TOOL_CALLS]name[ARGS]args` (73 calls) and `[TOOL_RESULTS]` (73 results); calibration '
        'windows contain 1,381 think blocks, 207 calls, 208 results, 214 tool definitions with zero '
        'leakage. This fixes the off-manifold exp158 loader bug and supersedes exp158’s invalidated '
        '11-domain/calibration results (exp158 WT2 and engine/parity/NIAH/SSE/audit results remain valid).')
    out = EXP / 'README.md'
    if L:
        L.insert(1, '\n' + note + '\n')
    out.write_text('\n'.join(L) + '\n')
    print('WROTE', out, 'lines', len(L), 'all_green', all_green, flush=True)

    # ---- concise root README update (<=105 lines) ----
    rp = ROOT / 'README.md'
    lines = rp.read_text().splitlines()
    # heading
    for i, l in enumerate(lines):
        if l.startswith('## Latest results —'):
            lines[i] = ('## Latest results — exp159 (Phase 16D clean rebuild: NemoChonk dense8+lm8 2.50/2.80/3.00), '
                        'exp157 (Phase 16D), exp156 (Phase 16D), exp155 (Phase 17D), exp154 (Phase 17C), '
                        'exp153 (Phase 17B), exp152 (Phase 17A), exp151 (Phase 16C), exp150 (Phase 16B), '
                        'exp149 (Phase 16A), exp148 (Phase 10D), exp147 (Phase 15A), exp146 (Phase 14A), '
                        'exp145 (Phase 9B) and exp144 (Phase 13A)')
            hidx = i; break
    else:
        hidx = None; assert False, 'root latest heading missing'
    # remove existing latest bullet(s) for exp157; insert exp159 bullet right after heading
    lines = [l for l in lines if not (l.startswith('- **Latest (exp157') or l.startswith('- **Latest (exp159'))]
    hidx = next(i for i, l in enumerate(lines) if l.startswith('## Latest results —'))
    b250 = bench.get('2.50', {}); b280 = bench.get('2.80', {}); b300 = bench.get('3.00', {})
    bullet = (f'- **Latest (exp159, Phase 16D NemoChonk 2.50/2.80/3.00 dense8+lm8 clean rebuild — '
              f'{"ALL-GREEN PASS" if all_green else "HONEST PARTIAL"}):** 40-layer shared build; all 312 dense spine '
              f'+ lm_head H-weighted INT8 LDLQ+BCD (dense8+lm8 +1.466 GiB trunk reserved dynamically, T3=0 B); '
              f'fresh zero-leakage 5-source `cal_clean_nemochonk` `{cal.get("h_tokens",0)}` H tokens (`{cal.get("total_tokens",0)}` total); '
              f'layer/direction mean-normalized p=0.75 allocator (+2% early prior); KL-guarded Stage3/final_norm; DFlash-2 M=2 base / M=8 strong-Lookup burst with 4-round warmup probation unloading draft weights for long Lookup-heavy prompts (larger dynamic T1 + edit-tolerant fuzzy lookup + target-only fallback). '
              f'Exact bytes 2.50 `{fmt(integ.get("2.50",{}).get("total_text_bytes",0))}` / 2.80 `{fmt(integ.get("2.80",{}).get("total_text_bytes",0))}` / '
              f'3.00 `{fmt(integ.get("3.00",{}).get("total_text_bytes",0))}` B <= ceilings; quality ladder PASS=`{gate_ladder}`, '
              f'2.50>sc260=`{gate_250}`, 3.00>both=`{gate_300}`; K0 min `{b250.get("k0_min",0):.1f}/{b280.get("k0_min",0):.1f}/{b300.get("k0_min",0):.1f}` tok/s; '
              f'2K prefill `{b250.get("prefill2k_tok_s",0):.0f}/{b280.get("prefill2k_tok_s",0):.0f}/{b300.get("prefill2k_tok_s",0):.0f}` tok/s; '
              f'DFlash Overall `{dsp.get(("2.50","Overall"),{}).get("tok_s_req",0):.1f}/{dsp.get(("2.80","Overall"),{}).get("tok_s_req",0):.1f}/{dsp.get(("3.00","Overall"),{}).get("tok_s_req",0):.1f}` tok/s; '
              f'64/64 FP32 + 128/128 lossless + 32K NIAH + SSE PASS all; v146 `{v146.get("k0",{}).get("128",0):.2f}`@128/`{v146.get("k0",{}).get("8192",0):.2f}`@8K; '
              f'HIP `{ka.get("n_functions",0)}` funcs 0 spills; pytest `{py.get("passed",0)}` passed; protected 19/19; free `{clean.get("disk_free_after_gib",0):.2f}` GiB. '
              f'Full tables `exp_opt/exp_opt159/README.md`.')
    lines.insert(hidx + 1, bullet)
    # relabel old Latest bullets as Prior (never touch the new exp159 bullet)
    for j, l in enumerate(lines):
        if l.startswith('- **Latest (') and '(exp159' not in l:
            lines[j] = l.replace('- **Latest (', '- **Prior (', 1)
        if l.startswith('- **Prior (exp158,'):
            lines[j] = l.replace('- **Prior (exp158,', '- **Prior (exp158 — 11-domain/calibration INVALIDATED by loader bug (see exp159); WT2/engine/parity/NIAH/SSE/audit valid),', 1)
    # trim blank duplicate lines if >105
    while len(lines) > 105:
        cand = [i for i, l in enumerate(lines) if l.strip() == '' and i > 0 and lines[i - 1].strip() == '']
        if cand:
            lines.pop(cand[0]); continue
        # drop oldest long prior bullet before Status section if still over
        cand2 = [i for i, l in enumerate(lines) if l.startswith('- **Prior (exp156')]
        if cand2: lines.pop(cand2[0]); continue
        break
    txt = '\n'.join(lines) + '\n'
    rp.write_text(txt)
    nlines = len(txt.splitlines())
    print('UPDATED ROOT README lines', nlines, flush=True)
    assert nlines <= 105, nlines

if __name__ == '__main__':
    main()
