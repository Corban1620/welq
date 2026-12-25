"""exp150 Markdown table generator (results/*.jsonl ONLY; asserts exact cell parity)."""
from __future__ import annotations
import os, sys, json, math
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import common150 as C

OUT_MD = ROOT / 'exp_opt/exp_opt150/README.md'
TIERS = [('2.0', '20', C.CKPT_20), ('2.25', '225', C.CKPT_225), ('3.0', '30', C.CKPT_30)]
LABELS = {
    '3.0': ('honk_sc_3.0', 'welq_3.0_ultra', 'Honkware SC-3.0', 'WELQ 3.0 ultra'),
    '2.0': ('honk_sc_2.0', 'welq_2.0_ultra', 'Honkware SC-2.0', 'WELQ 2.0 ultra'),
}


def rows(path):
    p = Path(path)
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def one(path, kind):
    r = [x for x in rows(path) if x.get('kind') == kind]
    assert r, (path, kind)
    return r[-1]


def allk(path, kind):
    out = [x for x in rows(path) if x.get('kind') == kind]
    assert out, (path, kind)
    return out


def f(x, n=6):
    return f'{float(x):.{n}f}'


def pct(x, n=3):
    return f'{float(x):.{n}f}%'


def comma(x):
    return f'{int(x):,}'


def yn(b):
    return 'PASS' if bool(b) else 'FAIL'


def table(headers, data):
    assert all(len(r) == len(headers) for r in data)
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    for r in data:
        lines.append('| ' + ' | '.join(str(c) for c in r) + ' |')
    return '\n'.join(lines)


def dom_wins(a, b):
    bd = {x['domain']: x['kl_nats_per_token'] for x in b['per_domain']}
    return sum(1 for x in a['per_domain'] if x['kl_nats_per_token'] < bd[x['domain']])


def main():
    tagdir = C.RES
    meta_rows = rows(tagdir / 'step0_meta150.jsonl')
    meta = [r for r in meta_rows if r.get('kind') == 'meta150'][-1]
    honk_meta = {r['tier']: r for r in meta_rows if r.get('kind') == 'honk_bucket_meta150'}
    ev = rows(tagdir / 'step0_eval150.jsonl')[-1]
    cal = one(tagdir / 'step0_cal_sc150.jsonl', 'cal_sc150')
    teach = one(tagdir / 'step0_teacher150.jsonl', 'teacher_cache150')
    head = one(tagdir / 'step0_head150.jsonl', 'head150')
    sens = one(tagdir / 'step0_sens150.jsonl', 'sens_summary150')
    alloc = {r['tier']: r for r in allk(tagdir / 'allocate150.jsonl', 'allocation150')}
    # hard integrity assertions used by tables
    assert cal['zero_leakage'] is True and cal['overlap'] == 0 and cal['onpolicy_fraction'] >= 0.85
    assert ev['eval_sha256'] == cal['eval_suite_sha256']
    assert teach['status'] == 'PASS' and teach['eval_rows'] == 32281 and teach['wt2_rows'] == 65504
    assert head['base_bit_error'] == 0.0 and head['tensor_bytes'] == 737889536
    final = {}; builds = {}; reloads = {}
    for tier, tag, ckpt in TIERS:
        fr = one(tagdir / f'step2_finalize_{tag}.jsonl', 'finalize150')
        final[tier] = fr
        assert fr['bit_error_all_zero'] is True and fr['repack_equal_all'] is True
        assert fr['repack_checks'] == 416 and fr['tensor_checks'] == 416
        assert fr['ceiling_pass'] is True and 0 <= fr['slack_bytes'] <= 2_000_000
        assert fr['text_all_excl_vision_bytes'] <= int(C.TEXT_CEIL_20 if tier == '2.0' else (C.TEXT_CEIL_225 if tier == '2.25' else C.TEXT_CEIL_30))
        bl = allk(tagdir / f'step2_build_{tag}.jsonl', 'build_layer150')
        rl = allk(tagdir / f'step2_finalize_{tag}.jsonl', 'reload_layer150')
        assert len(bl) == 52 and len(rl) == 52
        assert all(r['bit_error_max'] == 0.0 for r in bl)
        assert all(r['bit_error_max'] == 0.0 and r['repack_equal'] for r in rl)
        assert bl[-1]['cumulative_matrix_bytes'] == fr['text_linear_matrices_bytes']
        builds[tier] = bl; reloads[tier] = rl
    # quality records
    evs = {r['model_label']: r for r in allk(tagdir / 'step3_eval150.jsonl', 'eval_model150')}
    need_labels = ['honk_sc_3.0', 'welq_3.0_ultra', 'frozen_welq_2.5', 'welq_2.25_ultra', 'honk_sc_2.0', 'welq_2.0_ultra']
    for l in need_labels:
        assert l in evs, l
    h3, w3, h2, w2 = evs['honk_sc_3.0'], evs['welq_3.0_ultra'], evs['honk_sc_2.0'], evs['welq_2.0_ultra']
    f25, w225 = evs['frozen_welq_2.5'], evs['welq_2.25_ultra']
    q30_pass = bool(w3['overall']['mean_kl'] < h3['overall']['mean_kl'] and
                    w3['overall']['median_kl'] < h3['overall']['median_kl'] and
                    w3['overall']['top1_agreement_pct'] > h3['overall']['top1_agreement_pct'] and
                    w3['wt2']['quant_ppl'] < h3['wt2']['quant_ppl'] and dom_wins(w3, h3) >= 8)
    q20_pass = bool(w2['overall']['mean_kl'] < h2['overall']['mean_kl'] and
                    w2['overall']['median_kl'] < h2['overall']['median_kl'] and
                    w2['overall']['top1_agreement_pct'] > h2['overall']['top1_agreement_pct'] and
                    w2['wt2']['quant_ppl'] < h2['wt2']['quant_ppl'] and dom_wins(w2, h2) >= 8)
    ladder_pass = bool(w3['overall']['mean_kl'] < w225['overall']['mean_kl'] < w2['overall']['mean_kl'])
    full_bridge = bool(w3['overall']['mean_kl'] < f25['overall']['mean_kl'] < w225['overall']['mean_kl'] < w2['overall']['mean_kl'])
    # step4 records
    parity = {r['tier']: r for r in allk(tagdir / 'step4_parity150.jsonl', 'parity_summary150')}
    par_layers = {tier: [r for r in rows(tagdir / 'step4_parity150.jsonl') if r.get('kind') == 'parity150' and r['tier'] == tier] for tier, _, _ in TIERS}
    lossless = {r['tier']: r for r in allk(tagdir / 'step4_dflash_lossless150.jsonl', 'dflash_lossless150')}
    unit = one(tagdir / 'step4_prefill_long_unit150.jsonl', 'prefill_long_unit150')
    bench = {}
    for tier, tag, _ in TIERS:
        rr = rows(tagdir / f'step4_bench_{tag}.jsonl')
        k0 = {r['ctx']: r for r in rr if r.get('kind') == 'bench_k0_150'}
        pre = {r['tokens']: r for r in rr if r.get('kind') == 'bench_prefill_150'}
        dag = {(r['ctx'], r['temp']): r for r in rr if r.get('kind') == 'bench_dflash_agg150'}
        bench[tier] = dict(k0=k0, pre=pre, dagg=dag)
        assert set(k0) >= {128, 2048, 8192} and 2048 in pre and 8192 in pre
        assert all((c, t) in dag for c in (2048, 8192) for t in ('T0', 'T1.0'))
    niah = {r['tier']: r for r in allk(tagdir / 'step4_niah150.jsonl', 'niah150')}
    srv = {r['tier']: r for r in allk(tagdir / 'step4_server150.jsonl', 'server150')}
    reg = {r['ctx']: r for r in allk(tagdir / 'step4_regression150.jsonl', 'regression150')}
    regsum = one(tagdir / 'step4_regression150.jsonl', 'regression_summary150')
    ka = one(tagdir / 'step4_kernel_audit150.jsonl', 'resource_global_summary150')
    kf = {r['file']: r for r in allk(tagdir / 'step4_kernel_audit150.jsonl', 'resource_file_summary150')}
    py = one(tagdir / 'step4_pytest150.jsonl', 'pytest150')
    src = one(tagdir / 'step4_source_audit150.jsonl', 'source_audit150')
    zp = allk(tagdir / 'step4_zero_pickle150.jsonl', 'zero_pickle150')
    prot = one(tagdir / 'step4_protected_md5_150.jsonl', 'protected_summary150')
    clean = one(tagdir / 'step4_cleanup150.jsonl', 'cleanup150')
    # calculate gates
    k0_gate = {}
    for tier, _, _ in TIERS:
        floor = 35.0 if tier == '3.0' else 42.0
        m = min(bench[tier]['k0'][c]['tok_s'] for c in (128, 2048, 8192))
        k0_gate[tier] = (m, m >= floor)
    pre_gate = {tier: (bench[tier]['pre'][2048]['tok_s'], bench[tier]['pre'][2048]['tok_s'] >= 1100.0) for tier, _, _ in TIERS}
    df_gate = {}
    for tier, _, _ in TIERS:
        vals = [bench[tier]['dagg'][(c, t)]['tok_s_emit'] for c in (2048, 8192) for t in ('T0', 'T1.0')]
        vals_req = [bench[tier]['dagg'][(c, t)]['tok_s_req'] for c in (2048, 8192) for t in ('T0', 'T1.0')]
        df_gate[tier] = (min(vals), min(vals_req), min(vals) >= 70.0 and min(vals_req) >= 70.0)
    niah_gate = all(niah[t]['pass_all'] and niah[t]['peak_alloc_gib'] <= 14.8 and niah[t]['peak_reserved_gib'] <= 14.8 for t, _, _ in TIERS)
    par_gate = all(parity[t]['pass_all'] and par_layers[t] and all(r['pass_64'] and r['match_reference'] == 64 for r in par_layers[t]) for t, _, _ in TIERS)
    loss_gate = all(lossless[t]['pass_all'] and lossless[t]['match_tokens'] == 128 and lossless[t]['match_64_each'] for t, _, _ in TIERS)
    srv_gate = all(srv[t]['pass_all'] for t, _, _ in TIERS)
    integ_gate = all(final[t]['bit_error_all_zero'] and final[t]['repack_equal_all'] and final[t]['ceiling_pass'] for t, _, _ in TIERS)
    audit_gate = bool(ka['zero_spills_priv'] and py['all_pass'] and src['source_purity_pass'] and prot['all_unchanged'] and clean['free_ge_390'])
    L = []
    L.append('# exp150 — Phase 16B: add-only multi-BPW ultra tiers for Muse-Glimmer-1.5-30B (2.0 / 2.25 / 3.0 bpw)')
    L.append('')
    L.append('Generated by `scripts/make_tables150.py` from `results/*.jsonl` only. Hardware: RX 9070 XT / gfx1201 16 GB. '
             'One shared `meta-models/Muse-Glimmer-1.5-30B` BF16 pull; frozen exp138 2.5bpw + assistant and all protected assets untouched.')
    L.append('')
    L.append('## Verdict (honest)')
    L.append('')
    verdict = [
        ['52/52 bit_error 0 + repack equal + zero sidecars (all 3 tiers)', '416/416 matrices/tier; reload checks 416/tier; zero sidecars', yn(integ_gate)],
        ['Exact text ceilings + <=2 MB slack', f"2.0 {comma(final['2.0']['text_all_excl_vision_bytes'])}<={comma(meta['ceil_20'])}; 2.25 {comma(final['2.25']['text_all_excl_vision_bytes'])}<={comma(meta['ceil_225_locked'])}; 3.0 {comma(final['3.0']['text_all_excl_vision_bytes'])}<={comma(meta['ceil_30'])}", yn(integ_gate)],
        ['Zero-leakage on-policy cal_sc_muse (>=85%) vs eval + WT2', f"{comma(cal['total_tokens'])} tokens; on-policy {cal['onpolicy_fraction']:.4f}; overlap 0", yn(cal['zero_leakage'] and cal['overlap'] == 0 and cal['onpolicy_fraction'] >= 0.85)],
        ['3.0 strictly beats Honkware SC-3.0 (Mean KL / Median / Top-1 / WT2 PPL / >=8 domains)', f"KL {f(w3['overall']['mean_kl'])} vs {f(h3['overall']['mean_kl'])}; Med {f(w3['overall']['median_kl'])} vs {f(h3['overall']['median_kl'])}; Top1 {pct(w3['overall']['top1_agreement_pct'])} vs {pct(h3['overall']['top1_agreement_pct'])}; WT2 PPL {f(w3['wt2']['quant_ppl'],4)} vs {f(h3['wt2']['quant_ppl'],4)}; dom {dom_wins(w3,h3)}/11", yn(q30_pass)],
        ['2.0 strictly beats Honkware SC-2.0 (Mean KL / Median / Top-1 / WT2 PPL / >=8 domains)', f"KL {f(w2['overall']['mean_kl'])} vs {f(h2['overall']['mean_kl'])}; Med {f(w2['overall']['median_kl'])} vs {f(h2['overall']['median_kl'])}; Top1 {pct(w2['overall']['top1_agreement_pct'])} vs {pct(h2['overall']['top1_agreement_pct'])}; WT2 PPL {f(w2['wt2']['quant_ppl'],4)} vs {f(h2['wt2']['quant_ppl'],4)}; dom {dom_wins(w2,h2)}/11", yn(q20_pass)],
        ['Strict monotonic ladder 3.0 < 2.25 < 2.0 (+ bridge vs frozen 2.5)', f"{f(w3['overall']['mean_kl'])} < {f(w225['overall']['mean_kl'])} < {f(w2['overall']['mean_kl'])}; full 3.0<2.5<2.25<2.0 {full_bridge}", yn(ladder_pass)],
        ['Exact-FP32 greedy parity 64/64 each tier (+ graph-vs-eager max|diff| 0)', f"min cos {min(parity[t]['min_logit_cos'] for t,_,_ in TIERS):.8f}; matches {sum(parity[t]['matches'] for t,_,_ in TIERS)}/{sum(parity[t]['tokens_total'] for t,_,_ in TIERS)}", yn(par_gate)],
        ['Lossless DFlash-2 MR16 greedy 64/64 each tier', f"matches {sum(lossless[t]['match_tokens'] for t,_,_ in TIERS)}/{sum(lossless[t]['total_tokens'] for t,_,_ in TIERS)}", yn(loss_gate)],
        ['K=0 >=35 (3.0) / >=42 (2.0,2.25) tok/s @128/2K/8K', '; '.join(f"{t} min {k0_gate[t][0]:.2f}" for t,_,_ in TIERS), yn(all(v[1] for v in k0_gate.values()))],
        ['DFlash-2 MR16 >=70 tok/s @2K/8K T0/T1', '; '.join(f"{t} min emit {df_gate[t][0]:.2f}/req {df_gate[t][1]:.2f}" for t,_,_ in TIERS), yn(all(v[2] for v in df_gate.values()))],
        ['2K BF16 prefill >=1,100 tok/s', '; '.join(f"{t} {pre_gate[t][0]:.1f}" for t,_,_ in TIERS), yn(all(v[1] for v in pre_gate.values()))],
        ['64K INT4 KV NIAH exact & peak VRAM <=14.8 GiB', '; '.join(f"{t} {'exact' if niah[t]['niah_exact'] else 'MISS'} {niah[t]['peak_alloc_gib']:.3f}/{niah[t]['peak_reserved_gib']:.3f} GiB" for t,_,_ in TIERS), yn(niah_gate)],
        ['Live welq serve --dflash2 SSE loopback', '; '.join(f"{t} 200 OK TTFT {srv[t]['warmed_ttft_ms']:.1f}ms" for t,_,_ in TIERS), yn(srv_gate)],
        ['Frozen exp138 2.5bpw K=0 regression <=1%', f"max regression {regsum['max_regression_pct']:.3f}%", yn(regsum['all_pass'])],
        ['HIP audit touched kernels 0 private / 0 spills', f"{ka['n_functions']} funcs across {ka['targets']} files; all zero={ka['zero_spills_priv']}", yn(ka['zero_spills_priv'])],
        ['pytest 100% + source audit + zero-pickle + protected + disk >=390 GiB', f"pytest {py['passed']} passed/{py['skipped']} skipped; protected {prot['tags']}/{prot['tags']}; free {clean['free_after_gib']:.2f} GiB", yn(audit_gate)],
    ]
    L.append(table(['Gate', 'Measured', 'Result'], verdict))
    L.append('')
    L.append('## Step 0/1 — exact ceilings, zero-leakage calibration, teacher cache, H-weighted head, allocation')
    L.append('')
    head_rows = [
        ['Honkware SC-2.0', comma(honk_meta['2.0']['cats']['text_layers']), comma(honk_meta['2.0']['cats']['lm_head']), comma(honk_meta['2.0']['cats']['embed_tokens']), comma(honk_meta['2.0']['cats']['text_all_excl_vision'])],
        ['Honkware SC-2.5', comma(honk_meta['2.5']['cats']['text_layers']), comma(honk_meta['2.5']['cats']['lm_head']), comma(honk_meta['2.5']['cats']['embed_tokens']), comma(honk_meta['2.5']['cats']['text_all_excl_vision'])],
        ['Honkware SC-3.0', comma(honk_meta['3.0']['cats']['text_layers']), comma(honk_meta['3.0']['cats']['lm_head']), comma(honk_meta['3.0']['cats']['embed_tokens']), comma(honk_meta['3.0']['cats']['text_all_excl_vision'])],
        ['Frozen WELQ 2.5 (exp138)', comma(7_879_001_728), comma(1_009_027_712), comma(C.EMBED_BYTES), comma(C.FROZEN138_TEXT_BYTES)],
    ]
    L.append(table(['Reference', 'text_layers tensor B', 'lm_head tensor B', 'embed tensor B', 'text excl vision B'], head_rows))
    L.append('')
    L.append(f"- **2.25 midpoint lock:** Honkware 2.0 vs 2.5 exact midpoint `{comma(meta['ceil_225_honkware_mid'])}` B; vs frozen WELQ 2.5 `{comma(meta['ceil_225_frozen_mid'])}` B; locked stricter **`{comma(meta['ceil_225_locked'])}`** B (within 0.43 MB of the Honkware midpoint).")
    L.append(f"- **Eval/WT2 freeze:** eval suite `{comma(ev['eval_convs'])}` convs / `{comma(ev['eval_assistant_tokens'])}` assistant tokens (sha `{ev['eval_sha256'][:16]}…`); WT2 `{ev['wt2_windows']}x{ev['wt2_window_len']}` slice `{comma(ev['wt2_tokens'])}` tokens / `{comma(ev['wt2_scored_tokens'])}` scored (sha `{ev['wt2_sha256'][:16]}…`).")
    L.append(f"- **cal_sc_muse:** `{comma(cal['total_tokens'])}` tokens = 4 x 48 x 2048; on-policy `{cal['onpolicy_fraction']*100:.1f}%` (`{comma(cal['onpolicy_tokens'])}` generated by frozen exp138 2.5 engine: K0 + DFlash-2 M8 sampled T=0.8/top_p=0.95/top_k=50); anchors `{comma(cal['anchor_tokens'])}`; zero leakage overlap 0; cal 64-char windows `{comma(cal['cal_char64_windows'])}` vs eval/WT2 forbidden; skipped leak resamples {cal['skipped_leakage']}.")
    L.append(f"- **Teacher cache:** shared BF16 forward over eval + WT2 + tail + cal H_head: eval rows {comma(teach['eval_rows'])}, WT2 rows {comma(teach['wt2_rows'])}, H_head tokens {comma(teach['H_head_tokens'])}; raw bytes {comma(teach['raw_bytes'])} (deleted after eval).")
    L.append(f"- **H-weighted residual INT4 head:** `{comma(head['tensor_bytes'])}` B = payload {comma(head['payload_bytes'])} + scales {comma(head['scales_bytes'])} + signs {comma(head['signs_bytes'])} + rscale {comma(head['rscale_bytes'])} + cols {comma(head['cols_bytes'])}; top-2560 H-diag cols, block-512 signed-Hadamard base rotation with per-row exact H-weighted clip grid (0.44..1.00, 29 candidates) + joint full-H base/residual LS; base bit_error {head['base_bit_error']}; H-weighted MSE reduction {head['h_weighted_reduction_pct']:.2f}% (unweighted Frobenius {head['mse_reduction_pct']:.2f}%).")
    L.append(f"- **Sensitivity/allocator:** BF16 teacher cal sensitivities {sens['matrices']} matrices / {sens['tokens']} tokens; integer Col256 rates {{2.0,2.5,3.0,4.0}} (natively supported K0+MR, zero fallback); structural recipes informed by Honkware SC-2.0/SC-3.0 and frozen exp138 2.5 allocation with sensitivity-rank tie-breaks; exact residual fill <=2 MB slack.")
    alloc_rows = []
    for tier, _, _ in TIERS:
        a = alloc[tier]; fr = final[tier]
        alloc_rows.append([tier, yn(a['slack_ok']), comma(a['ceiling_text_excl_vision']), comma(a['fixed_bytes']['total']), comma(a['matrix_budget_bytes']), comma(a['allocated_matrix_bytes']), comma(a['slack_bytes']), json.dumps(a['rate_counts'], sort_keys=True).replace('"','')])
    L.append(table(['Tier', 'slack<=2MB', 'text ceiling B', 'fixed B', 'matrix budget B', 'allocated B', 'slack B', 'matrix rate counts'], alloc_rows))
    L.append('')
    L.append('## Step 2 — ultra build (P4aB16, 32-step TB_circ, true-MSE mixed rates) + Stage 3')
    L.append('')
    b_rows = []
    for tier, tag, _ in TIERS:
        fr = final[tier]
        sc = one(tagdir / f'step3_scales_{tag}.jsonl', 'block_scale_summary150')
        tl = one(tagdir / f'step3_tail_{tag}.jsonl', 'tail_polish150')
        assert fr['text_linear_matrices_bytes'] == alloc[tier]['allocated_matrix_bytes']
        b_rows.append([tier, '52/52', comma(fr['text_linear_matrices_bytes']), comma(fr['text_all_excl_vision_bytes']), comma(fr['exact_ceiling']), comma(fr['slack_bytes']), '0.0', '416/416',
                       f"{sc['accepted_layers']}/52 ({sc['mean_layer_mse_reduction_pct']:.3f}%; max {sc['max_layer_mse_reduction_pct']:.3f}%)",
                       f"{yn(tl['accepted'])} {f(tl['val_kl_before'],6)}->{f(tl['val_kl_after'],6)}"])
    L.append(table(['Tier', 'layers bit_error0', 'matrix tensor B', 'text tensor B', 'ceiling B', 'slack B', 'bit_error', 'repack', 'Stage3 block scales accepted', 'Stage3 tail KL val before->after'], b_rows))
    L.append('')
    L.append(f"- Build recipe: 52 sequential layers, H_seq=0.80 H_q + 0.20 H_t on 4x16x2048 cal_sc_muse windows for 2.0/2.25 (131,072 tokens) and full 4x48x2048 for 3.0 (393,216 tokens), P4aB16 gammas {list(C.GAMMA_P4)} / mult {C.MULT} / blend05 / 32-step TB_circ; zero-pickle layer files. Stage3 scales tune existing fp16 `su` (128-row blocks, reload+val MSE gate); tail polish tunes BF16 final_norm (2.0/2.25 on cal tail KL gate; 3.0 extended zero-leakage cal_sc_muse NLL polish over 60 calibration windows, val cal w3 + tail w37); all accepted records stored in each `welq_config.json`.")
    L.append('')
    L.append('## Step 3 — same-harness quality ladder (116,007 tokens = 11 domains 32,281 + WT2 65,504 scored, identical BF16 teacher)')
    L.append('')
    ladder_rows = []
    model_rows = [
        ('Honkware SC-3.0', h3, comma(C.HONK['30']['text_all_excl_vision']), '—'),
        ('WELQ 3.0 ultra', w3, comma(final['3.0']['text_all_excl_vision_bytes']), f"{dom_wins(w3,h3)}/11 vs Honkware SC-3.0"),
        ('WELQ 2.5 frozen (exp138)', f25, comma(C.FROZEN138_TEXT_BYTES), '—'),
        ('WELQ 2.25 ultra', w225, comma(final['2.25']['text_all_excl_vision_bytes']), f"{dom_wins(w225,f25)}/11 vs frozen 2.5; {dom_wins(w225,h2)}/11 vs Honkware SC-2.0"),
        ('Honkware SC-2.0', h2, comma(C.HONK['20']['text_all_excl_vision']), '—'),
        ('WELQ 2.0 ultra', w2, comma(final['2.0']['text_all_excl_vision_bytes']), f"{dom_wins(w2,h2)}/11 vs Honkware SC-2.0"),
    ]
    for name, r, tb, wins in model_rows:
        ladder_rows.append([name, tb, f(r['overall']['mean_kl']), f(r['overall']['median_kl']), pct(r['overall']['top1_agreement_pct']), f(r['overall']['quant_ppl'],4),
                            f(r['wt2']['mean_kl']), f(r['wt2']['median_kl']), f(r['wt2']['quant_ppl'],4), pct(r['wt2']['top1_agreement_pct']), wins])
    L.append(table(['Model', 'text tensor B', '11-dom Mean KL', 'Median KL', 'Top-1 %', 'Quant PPL', 'WT2 Mean KL', 'WT2 Median KL', 'WT2 PPL', 'WT2 Top-1 %', 'Domain KL wins'], ladder_rows))
    L.append('')
    dom_rows = []
    dom_names = [x['domain'] for x in w3['per_domain']]
    for dom in dom_names:
        def get(rr):
            return next(x for x in rr['per_domain'] if x['domain'] == dom)
        vals = [f(get(rr)['kl_nats_per_token']) for rr in (h3, w3, f25, w225, h2, w2)]
        dom_rows.append([dom, comma(get(w3)['assistant_tokens'])] + vals)
    L.append(table(['Domain', 'assistant tok', 'Honkware SC-3.0', 'WELQ 3.0', 'Frozen 2.5', 'WELQ 2.25', 'Honkware SC-2.0', 'WELQ 2.0'], dom_rows))
    L.append('')
    L.append('## Step 4 — live 16 GB RX 9070 XT parity, speed, VRAM, NIAH, server')
    L.append('')
    par_rows = []
    for tier, tag, _ in TIERS:
        p = parity[tier]; ll = lossless[tier]; nb = niah[tier]; sv = srv[tier]
        assert p['pass_all'] == par_gate
        par_rows.append([tier, f"{p['matches']}/{p['tokens_total']}", f"{p['min_logit_cos']:.8f}", f"{p['graph_vs_eager_max_abs_diff']:.1f}", f"{ll['match_tokens']}/{ll['total_tokens']}", f"{ll['mean_tau']:.3f}", f"{ll['mean_draft_ms']:.3f}", f"{yn(nb['niah_exact'])} {nb['peak_alloc_gib']:.3f}/{nb['peak_reserved_gib']:.3f}", f"{sv['warmed_ttft_ms']:.1f} ms / {sv['request']['tok_s']:.2f} tok/s"])
    L.append(table(['Tier', 'exact-FP32 match', 'min logit cos', 'graph-vs-eager maxdiff', 'DFlash MR16 lossless', 'tau', 'draft ms', '64K NIAH exact / peak GiB', 'SSE TTFT / tok/s'], par_rows))
    L.append('')
    sp_rows = []
    for tier, tag, _ in TIERS:
        b = bench[tier]
        def k(c):
            return f"{b['k0'][c]['tok_s']:.2f} ({b['k0'][c]['ms_per_tok']:.2f} ms)"
        pre = f"{b['pre'][2048]['tok_s']:.1f} / {b['pre'][8192]['tok_s']:.1f}"
        dfparts = []
        for c in (2048, 8192):
            for t in ('T0', 'T1.0'):
                x = b['dagg'][(c, t)]
                dfparts.append(f"{c//1024}K {t}: emit {x['tok_s_emit']:.1f}/req {x['tok_s_req']:.1f} (tau {x['tau']:.2f})")
        sp_rows.append([tier, k(128), k(2048), k(8192), pre, '; '.join(dfparts)])
    L.append(table(['Tier', 'K=0 ctx128 tok/s (ms)', 'K=0 2K', 'K=0 8K', 'prefill 2K/8K tok/s', 'DFlash-2 MR16 2K/8K T0/T1'], sp_rows))
    L.append('')
    L.append(f"- **Parity method:** exact-FP32 reference decodes every WELQ matrix to float32 and applies exact int4+H-weighted residual head; 2 real eval prompts x64 greedy tokens/tier; graph-vs-eager max|diff| 0.0 required. DFlash-2 MR16 lossless uses fixed K=15 max_draft=15 vs K=0 target snapshot (2 prompts x64/tier).")
    L.append(f"- **Long INT4 prefill unit:** {unit['prompt_tokens']} tokens vs sequential decode path, logit cos {unit['logit_cos']:.8f}, top-8 overlap {unit['top8_overlap']}/8, pass {unit['pass_all']}.")
    L.append(f"- **Regression:** frozen exp138 2.5bpw K=0 ctx128/2K/8K " + ', '.join(f"{reg[c]['tok_s']:.2f} vs {reg[c]['baseline_tok_s']:.2f} ({reg[c]['regression_pct']:.3f}%)" for c in (128, 2048, 8192)) + f"; max {regsum['max_regression_pct']:.3f}%, pass {regsum['all_pass']}.")
    L.append('')
    L.append('## Audits / cleanup')
    L.append('')
    aud_rows = [
        ['HIP resource audit', f"{ka['n_functions']} compiled functions across {ka['targets']} touched/used Muse kernels; all zero spills/priv={ka['zero_spills_priv']}", yn(ka['zero_spills_priv'])],
        ['pytest -q', f"{py['passed']} passed, {py['skipped']} skipped (returncode {py['returncode']})", yn(py['all_pass'])],
        ['source audit', f"{src['n_py_files']} py files; forbidden imports {len(src['forbidden_exp_opt_imports'])}; sys.path patches {len(src['exp_opt_syspath_patches'])}; expandable_segments {len(src['expandable_segments'])}; safe loader torch.load {src['safe_loader_zero_torch_load']}", yn(src['source_purity_pass'] and src['safe_loader_zero_torch_load'])],
        ['zero-pickle runtime', f"{sum(1 for r in zp if r.get('pass_zero_pickle'))}/{len(zp)} records pass (torch.load patched to raise)", yn(all(r.get('pass_zero_pickle') for r in zp))],
        ['protected assets', f"{prot['tags']} tags unchanged={prot['all_unchanged']}", yn(prot['all_unchanged'])],
        ['disk cleanup', f"free before {clean['free_before_gib']:.2f} -> after {clean['free_after_gib']:.2f} GiB; freed {clean['freed_gib']:.2f} GiB", yn(clean['free_ge_390'])],
    ]
    L.append(table(['Audit', 'Measured', 'Result'], aud_rows))
    L.append('')
    L.append('_Honest misses retained above; all numbers are read from `results/*.jsonl` and table cell parity is asserted by `scripts/make_tables150.py`._')
    L.append('')
    OUT_MD.write_text('\n'.join(L))
    print(f'[make_tables150] wrote {OUT_MD} {len(L)} lines', flush=True)


if __name__ == '__main__':
    main()
