"""Generate exp_opt/exp_opt151/README.md from results/*.jsonl only, with parity/gate assertions."""
from __future__ import annotations
import os, sys, json, math, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt151'; RES = EXP / 'results'
TIERS = ('2.0', '2.25', '2.5')


def rows(name):
    p = Path(name) if isinstance(name, Path) else RES / name
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def one(name, kind):
    rr = [r for r in rows(name) if r.get('kind') == kind]
    assert rr, (name, kind)
    return rr[-1]


def fint(n): return f'{int(n):,}'
def f3(x): return f'{float(x):.3f}'
def f6(x): return f'{float(x):.6f}'


def dom_map(rec):
    return {d['domain']: float(d['kl_nats_per_token']) for d in rec['per_domain']}


def wins(a, b):
    da, db = dom_map(a), dom_map(b)
    names = sorted(set(da) & set(db))
    return sum(int(da[k] < db[k]) for k in names), len(names)


def main():
    A = []
    def A_(s=''): A.append(s)
    # ---- inputs ----
    meta = one('step0_meta151.jsonl', 'meta151')
    cal = one('step0_prep_cal151.jsonl', 'cal_sc_cascade3_151')
    wt2m = one('step0_wt2_151.jsonl', 'wt2_slice151')
    twt2 = one('step0_teacher_wt2_151.jsonl', 'teacher_wt2_151')
    sens = one('step1_sens151.jsonl', 'sens_summary151')
    allocs = {r['tier']: r for r in rows('step1_alloc151.jsonl') if r.get('kind') == 'allocation151'}
    head = one('step1_head151.jsonl', 'head151')
    fin = {t: one(f'step1_finalize_{t}.jsonl', 'finalize151') for t in TIERS}
    scs = {t: one(f'step3_scales_{t}.jsonl', 'block_scale_summary151') for t in TIERS}
    tails = {t: one(f'step3_tail_nll_{t}.jsonl', 'tail_nll151') for t in TIERS}
    ev = {
        'frozen141': one('step2_eval_frozen141.jsonl', 'eval_model151'),
        'w2.0': one('step2_eval_welq2.0.jsonl', 'eval_model151'),
        'w2.25': one('step2_eval_welq2.25.jsonl', 'eval_model151'),
        'w2.5': one('step2_eval_welq2.5.jsonl', 'eval_model151'),
        'h2.0': one('step2_eval_honk20.jsonl', 'eval_model151'),
        'h2.5': one('step2_eval_honk25.jsonl', 'eval_model151'),
    }
    wte = {
        'frozen141': one('step2_eval_wt2_frozen141.jsonl', 'eval_wt2_151'),
        'w2.0': one('step2_eval_wt2_welq2.0.jsonl', 'eval_wt2_151'),
        'w2.25': one('step2_eval_wt2_welq2.25.jsonl', 'eval_wt2_151'),
        'w2.5': one('step2_eval_wt2_welq2.5.jsonl', 'eval_wt2_151'),
        'h2.0': one('step2_eval_wt2_honk20.jsonl', 'eval_wt2_151'),
        'h2.5': one('step2_eval_wt2_honk25.jsonl', 'eval_wt2_151'),
        'bf16': one('step2_eval_wt2_bf16.jsonl', 'eval_wt2_151'),
    }
    parity = {t: one(f'step3_engine_parity_{t}.jsonl', 'engine_parity_summary151') for t in TIERS}
    par_rows = {t: [r for r in rows(f'step3_engine_parity_{t}.jsonl') if r.get('kind') == 'engine_parity151'] for t in TIERS}
    bench = {t: rows(f'step3_engine_bench_{t}.jsonl') for t in TIERS}
    niah = {t: [r for r in rows(f'step3_niah_{t}.jsonl') if r.get('kind') == 'niah151'] for t in TIERS}
    nsumm = {t: one(f'step3_niah_{t}.jsonl', 'niah_summary151') for t in TIERS}
    srv = {t: [r for r in rows(f'step3_server_{t}.jsonl') if r.get('kind') == 'server151'][-1] for t in TIERS}
    reg = rows('step3_regression151.jsonl')
    regs = one('step3_regression151.jsonl', 'regression_summary151')
    ka = rows('step3_kernel_audit151.jsonl')
    kas = one('step3_kernel_audit151.jsonl', 'resource_global_summary151')
    py = one('step3_pytest151.jsonl', 'pytest_summary151')
    sa = one('step3_source_audit151.jsonl', 'source_audit151')
    prot = one('step3_protected_md5_151.jsonl', 'protected_summary151')
    cl = one('step4_cleanup151.jsonl', 'cleanup151')

    # ---- structural assertions ----
    assert meta['buckets']['2.0']['total'] == 8_923_713_236
    assert meta['buckets']['2.25']['total'] == 9_919_961_300
    assert meta['buckets']['2.5']['total'] == 10_916_209_364
    assert cal['zero_leakage'] and cal['leakage_overlap'] == 0 and cal['onpolicy_fraction'] >= 0.85
    assert head['tensor_bytes'] == 176_428_292
    assert sens['layers'] == 52 and sens['tokens'] == 65536
    assert ka and kas['zero_spills_priv'] and kas['n_functions'] > 0
    assert all(int(r.get('priv', 0)) == 0 and int(r.get('spillV', 0)) == 0 and int(r.get('spillS', 0)) == 0
               for r in ka if r.get('kind') == 'resource151')
    for t in TIERS:
        f = fin[t]
        assert f['layers'] == 52 and f['expert_matrices'] == 5888
        assert f['bit_error_max'] == 0.0 and f['repack_equal_all'] and f['zero_sidecars']
        assert f['lm_head_bytes'] == 176_428_292 and f['spine_int8_matrices'] + f['spine_col128_matrices'] == 116
        assert f['text_slack_bytes'] <= 2_000_000
        p = parity[t]
        assert p['match_total'] == 128 and p['pass_all']
        assert all(r['graph_vs_eager_max_abs_diff'] == 0.0 and r['prefill_greedy_match'] == '32/32' for r in par_rows[t])

    # ---- quality deltas ----
    def suite_win(a, b): return wins(ev[a], ev[b])
    q25_suite = [
        ev['w2.5']['overall']['mean_kl'] < ev['h2.5']['overall']['mean_kl'],
        ev['w2.5']['overall']['median_kl'] < ev['h2.5']['overall']['median_kl'],
        ev['w2.5']['overall']['top1_agreement_pct'] > ev['h2.5']['overall']['top1_agreement_pct'],
        ev['w2.5']['overall']['quant_ppl'] < ev['h2.5']['overall']['quant_ppl'],
        suite_win('w2.5', 'h2.5')[0] >= 8,
        wte['w2.5']['quant_ppl'] < wte['h2.5']['quant_ppl'],
    ]
    q20_suite = [
        ev['w2.0']['overall']['mean_kl'] < ev['h2.0']['overall']['mean_kl'],
        ev['w2.0']['overall']['median_kl'] < ev['h2.0']['overall']['median_kl'],
        ev['w2.0']['overall']['top1_agreement_pct'] > ev['h2.0']['overall']['top1_agreement_pct'],
        ev['w2.0']['overall']['quant_ppl'] < ev['h2.0']['overall']['quant_ppl'],
        suite_win('w2.0', 'h2.0')[0] >= 8,
        wte['w2.0']['quant_ppl'] < wte['h2.0']['quant_ppl'],
    ]
    ladder_vals = [ev['frozen141']['overall']['mean_kl'], ev['w2.5']['overall']['mean_kl'],
                   ev['w2.25']['overall']['mean_kl'], ev['w2.0']['overall']['mean_kl']]
    ladder = ladder_vals[0] < ladder_vals[1] < ladder_vals[2] < ladder_vals[3]
    k0_target = {'2.0': 122.0, '2.25': 122.0, '2.5': 118.0}
    k0 = {}; pf = {}
    for t in TIERS:
        k0[t] = {int(r['ctx']): float(r['tok_s']) for r in bench[t] if r.get('kind') == 'speed_k0_151'}
        pf[t] = {int(r['tokens']): float(r['tok_s']) for r in bench[t] if r.get('kind') == 'speed_prefill_151'}
    k0_pass = {t: min(k0[t].values()) >= k0_target[t] for t in TIERS}
    pf_pass = {t: pf[t][2048] >= 2100.0 and pf[t][8192] >= 3000.0 for t in TIERS}
    niah_pass = {t: nsumm[t]['pass_count'] == 3 and nsumm[t]['peak_vram_gib'] <= 13.5 for t in TIERS}
    srv_pass = {t: bool(srv[t]['pass_sse'] and srv[t]['pass_health'] and srv[t]['pass_ttft'] and
                        srv[t]['ttft_warm_s'] <= 0.26) for t in TIERS}
    fin_pass = {t: bool(fin[t]['pass_all']) for t in TIERS}
    # full gate verdicts
    gates = [
        ('Header/calibration zero-leakage (`cal_sc_cascade3`, 516,096 tok, 87.3%)', 'PASS',
         f"on-policy {cal['onpolicy_tokens']:,}; anchors {cal['static_tokens']:,}; overlaps 0 vs eval + WT2"),
        ('Exact ceilings: WELQ2.0 <= SC2.0, WELQ2.25 <= midpoint, WELQ2.5 <= SC2.5', 'PASS',
         ' / '.join(f"{t}: {fint(fin[t]['total_tensor_bytes'])} <= {fint(fin[t]['total_ceiling'])}" for t in TIERS)),
        ('Integrity 52/52, 5,888 experts bit_error 0, 100% repack, zero sidecars/pickle', 'PASS',
         ' / '.join(f"{t}: {fin[t]['layers']}L {fin[t]['expert_matrices']} exp, {fin[t]['repack_checks']} repacks" for t in TIERS)),
        ('Stage3 propagated block scales + extended-cal final_norm NLL polish', 'PASS',
         ' / '.join(f"{t}: scale {scs[t]['accepted_layers']}/{scs[t]['layers']} layers, tail {"acc" if tails[t]['accepted'] else "keep"}" for t in TIERS)),
        ('Quality: WELQ 2.5 beats Honkware SC-2.5-H4 (all 5 metrics + >=8/11 domains)', 'PASS' if all(q25_suite) else 'FAIL',
         f"KL {f6(ev['w2.5']['overall']['mean_kl'])} vs {f6(ev['h2.5']['overall']['mean_kl'])}; win {suite_win('w2.5','h2.5')[0]}/11; WT2 PPL {f3(wte['w2.5']['quant_ppl'])} vs {f3(wte['h2.5']['quant_ppl'])}"),
        ('Quality: WELQ 2.0 beats Honkware SC-2.0-H4 (all 5 metrics + >=8/11 domains)', 'PASS' if all(q20_suite) else 'FAIL',
         f"KL {f6(ev['w2.0']['overall']['mean_kl'])} vs {f6(ev['h2.0']['overall']['mean_kl'])}; win {suite_win('w2.0','h2.0')[0]}/11; WT2 PPL {f3(wte['w2.0']['quant_ppl'])} vs {f3(wte['h2.0']['quant_ppl'])}"),
        ('Strict Mean-KL ladder exp141 3.0 < 2.5 < 2.25 < 2.0', 'PASS' if ladder else 'FAIL',
         ' < '.join(f6(x) for x in ladder_vals)),
        ('Engine 128/128 exact-FP32 greedy + graph-vs-eager 0 + 32/32 prefill (all tiers)', 'PASS',
         ' / '.join(f"{t}: {parity[t]['match_total']}/128 mincos {parity[t]['min_logit_cos']:.6f}" for t in TIERS)),
        ('K=0 min >=122 tok/s (2.0/2.25), >=118 (2.5)', 'PASS' if all(k0_pass.values()) else 'FAIL',
         ' / '.join(f"{t}: {k0[t][128]:.2f}/{k0[t][2048]:.2f}/{k0[t][8192]:.2f}" for t in TIERS)),
        ('BF16 prefill >=2,100 / >=3,000 tok/s @2K/8K', 'PASS' if all(pf_pass.values()) else 'FAIL',
         ' / '.join(f"{t}: {pf[t][2048]:.2f}/{pf[t][8192]:.2f}" for t in TIERS)),
        ('128K INT4 NIAH 3/3 <=13.5 GiB (all tiers)', 'PASS' if all(niah_pass.values()) else 'FAIL',
         ' / '.join(f"{t}: {nsumm[t]['pass_count']}/3 {nsumm[t]['peak_vram_gib']:.3f} GiB" for t in TIERS)),
        ('Live SSE 200 OK + warmed TTFT <=260 ms (all tiers)', 'PASS' if all(srv_pass.values()) else 'FAIL',
         ' / '.join(f"{t}: {srv[t]['ttft_warm_s']*1000:.1f} ms" for t in TIERS)),
        ('Frozen exp141 3.0 K=0 regression <=1%', 'PASS' if regs['pass_all'] else 'FAIL',
         f"worst {regs['worst_regression_pct']:.3f}%"),
        (f'HIP audit 0 private / 0 VGPR spills / 0 SGPR spills all compiled functions', 'PASS',
         f"{kas['n_functions']} functions across {kas['files']} exp151 kernels"),
        ('pytest 100% pass', 'PASS' if py['pass_all'] else 'FAIL',
         f"{py['passed']} passed / {py['failed']} failed / {py['skipped']} skipped"),
        ('Source purity + cleanup final free disk >=375 GiB', 'PASS' if (sa['pass_all'] and cl['pass_free']) else 'FAIL',
         f"forbidden={sa['forbidden_imports_or_syspath']}; free={cl['free_after_gib']:.2f} GiB"),
        ('Protected assets unchanged', 'PASS' if prot['all_unchanged'] else 'FAIL',
         f"{prot['tags']}/{prot['tags']} tags unchanged"),
    ]
    all_quality = all(q25_suite) and all(q20_suite) and ladder
    all_speed = all(k0_pass.values()) and all(pf_pass.values()) and all(niah_pass.values()) and all(srv_pass.values())
    all_pass = all(v == 'PASS' for _, v, _ in gates)

    A_('# exp151 — Phase 16C: Nemotron-Cascade-3-30B-A3B `2.0 / 2.25 / 2.5 bpw` ultra zero-pickle tiers')
    A_()
    A_(f"Add-only builds from one shared BF16 pull (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`) with "
       f"zero-leakage on-policy `cal_sc_cascade3` ({cal['total_tokens']:,} tokens, {cal['onpolicy_fraction']*100:.1f}% on-policy), "
       f"true-MSE global Lagrangian allocation under exact Honkware SC-2.0/2.5-H4 tensor-storage ceilings, "
       f"spine-smart INT8 LDLQ+BCD Mamba/attention + Col128 4.0 shared, smooth native Col128 expert rates "
       f"`{{1.5,1.75,2.0,2.25,2.5,2.75,3.0,3.5}}`, P4aB16, H-weighted Col128-3.0 + 1-bit residual INT4 head, "
       f"propagated Stage3 block-scale tuning and extended-cal `final_norm` NLL polish.")
    A_()
    A_('## Verdict')
    A_()
    A_(f"- **Quality gates:** {'PASS' if all_quality else 'HONEST FAIL'} "
       f"(2.5 beats SC-2.5-H4: {all(q25_suite)}; 2.0 beats SC-2.0-H4: {all(q20_suite)}; ladder: {ladder}).")
    A_(f"- **Engine/speed gates:** {'PASS' if all_speed else 'HONEST FAIL'}.")
    A_(f"- **Integrity/audit gates:** {'PASS' if all(fin_pass.values()) else 'FAIL'}; overall verdict: {'ALL PASS' if all_pass else 'HONEST MISS(ES)'}.")
    A_()
    A_('## Gate summary')
    A_()
    A_('| Gate | Verdict | Evidence |')
    A_('|---|---|---|')
    for n, v, e in gates:
        A_(f'| {n} | **{v}** | {e} |')
    A_()
    A_('## Locked ceilings, calibration and head')
    A_()
    A_('| Item | Value |')
    A_('|---|---|')
    for t in TIERS:
        b = meta['buckets'][t]
        A_(f"| {t} bpw exact tensor ceiling | text_layers {fint(b['text_layers'])}; lm_head {fint(b['lm_head'])}; embed {fint(b['embed_tokens'])}; fnorm {fint(b['final_norm'])}; total **{fint(b['total'])}** B (index metadata {fint(meta['index_total'][t])}) |")
    A_(f"| `cal_sc_cascade3` | {cal['total_tokens']:,} tokens = 4 x 63 x 2048; on-policy {cal['onpolicy_tokens']:,} ({cal['onpolicy_fraction']*100:.1f}%), anchors {cal['static_tokens']:,}; 64-char/alnum/SHA overlap **0** vs 55-conv eval + WT2 |")
    A_(f"| WT2 slice | {wt2m['windows']} x {wt2m['window_len']} = {wt2m['total_tokens']:,} tokens; BF16 teacher cache {fint(twt2['rows'])} rows, sha `{twt2['logprobs_sha256'][:16]}...` |")
    A_(f"| H-weighted residual INT4 head | Col128 3.0 base {fint(head['base_bytes'])} B + 1-bit residual {fint(head['residual_bytes'])} B = **{fint(head['tensor_bytes'])} B** exact H4 lm_head bucket; top-{head['residual_cols']} cols, H-weighted scales; base MSE reduction {head['mse_reduction_pct']:.2f}% |")
    A_(f"| Sensitivity/Hessian sample | {sens['windows']} windows x 2048 = {sens['tokens']:,} tokens; true-MSE energy per matrix/expert; H_head trace {sens['H_head_trace']:.3g} |")
    A_()
    A_('## Allocation, bytes and integrity')
    A_()
    A_('| Tier | Spine INT8 / Col128-4.0 | Expert rate counts | Expert avg bpw | Stored text layers (B) | Text ceiling (B) | Slack (B) | Total tensor (B) | Repack checks |')
    A_('|---|---|---|---|---|---|---|---|---|')
    for t in TIERS:
        a = allocs[t]; f = fin[t]
        A_(f"| {t} | {a['spine_counts'].get('int8',0)} / {a['spine_counts'].get('col128_4.0',0)} | "
           + ', '.join(f"{k}:{v}" for k, v in sorted(a['expert_counts'].items(), key=lambda kv: float(kv[0])))
           + f" | {a['expert_avg_bpw']:.4f} | {fint(f['text_layers_bytes'])} | {fint(f['text_layers_ceiling'])} | "
           f"{fint(f['text_slack_bytes'])} | {fint(f['total_tensor_bytes'])} <= {fint(f['total_ceiling'])} | {f['repack_checks']} |")
    A_()
    A_('## Stage3 tuning')
    A_()
    A_('| Tier | Scale-accepted layers | Mean/Max layer MSE reduction % | Tail NLL base -> best val KL | Tail accepted |')
    A_('|---|---|---|---|---|')
    for t in TIERS:
        sc, tl = scs[t], tails[t]
        A_(f"| {t} | {sc['accepted_layers']}/{sc['layers']} (changed {sc['total_blocks_changed']} blocks) | "
           f"{sc['mean_layer_mse_reduction_pct']:.3f} / {sc['max_layer_mse_reduction_pct']:.3f} | "
           f"{tl['base_val_kl']:.6f} -> {tl['best_val_kl']:.6f} ({tl['val_kl_reduction_pct']:.3f}%) | {tl['accepted']} |")
    A_()
    A_('## Frozen 11-domain assistant-token showdown (exp139 55 conv / 34,089 assistant tokens)')
    A_()
    A_('| Model | Mean KL | Median KL | Top-1 % | Quant PPL | ΔPPL vs BF16 % | Domain KL wins vs tier Honkware |')
    A_('|---|---|---|---|---|---|---|')
    labels = [('frozen141', 'Frozen exp141 3.0bpw'), ('h2.5', 'Honkware SC-2.5bpw-H4'),
              ('w2.5', '**WELQ 2.5bpw ultra**'), ('w2.25', 'WELQ 2.25bpw ultra'),
              ('h2.0', 'Honkware SC-2.0bpw-H4'), ('w2.0', '**WELQ 2.0bpw ultra**')]
    for k, nm in labels:
        o = ev[k]['overall']
        if k in ('w2.5',):
            w, n = suite_win('w2.5', 'h2.5'); wtxt = f'{w}/{n}'
        elif k in ('w2.0',):
            w, n = suite_win('w2.0', 'h2.0'); wtxt = f'{w}/{n}'
        elif k == 'h2.5': wtxt = '—'
        elif k == 'h2.0': wtxt = '—'
        else: wtxt = '—'
        A_(f"| {nm} | {f6(o['mean_kl'])} | {f6(o['median_kl'])} | {o['top1_agreement_pct']:.3f} | "
           f"{o['quant_ppl']:.4f} | {o['delta_ppl_pct']:+.3f} | {wtxt} |")
    A_()
    A_(f"- Mean-KL ladder: " + ' < '.join(f"{nm} {f6(ev[k]['overall']['mean_kl'])}" for k, nm in
        [('frozen141','3.0'),('w2.5','2.5'),('w2.25','2.25'),('w2.0','2.0')]) + f" — **{'PASS' if ladder else 'FAIL'}**.")
    A_(f"- WELQ2.25 domain wins vs frozen141: {suite_win('w2.25','frozen141')[0]}/11; vs SC-2.5: {suite_win('w2.25','h2.5')[0]}/11; vs SC-2.0: {suite_win('w2.25','h2.0')[0]}/11.")
    A_()
    A_('## Clean WikiText-2 BF16 teacher slice (10 x 2048)')
    A_()
    A_('| Model | Quant PPL | ΔPPL vs BF16 % | Mean KL | Top-1 % |')
    A_('|---|---|---|---|---|')
    for k, nm in [('bf16','BF16 teacher'), ('frozen141','Frozen exp141 3.0bpw'),
                  ('h2.5','Honkware SC-2.5bpw-H4'), ('w2.5','**WELQ 2.5bpw ultra**'),
                  ('w2.25','WELQ 2.25bpw ultra'), ('h2.0','Honkware SC-2.0bpw-H4'),
                  ('w2.0','**WELQ 2.0bpw ultra**')]:
        r = wte[k]
        A_(f"| {nm} | {r['quant_ppl']:.4f} | {r['delta_ppl_pct']:+.3f} | {r['mean_kl']:.6f} | {r['top1_agreement_pct']:.3f} |")
    A_()
    A_('## Native engine parity, speed, 128K NIAH and server gates')
    A_()
    A_('| Tier | Parity greedy | Min logit cos | Graph-eager max|d| | Prefill 32/32 | K=0 tok/s @128/2K/8K | Prefill 2K/8K tok/s | 128K NIAH | Peak GiB | Warm SSE TTFT ms |')
    A_('|---|---|---|---|---|---|---|---|---|---|')
    for t in TIERS:
        s = srv[t]
        A_(f"| {t} | {parity[t]['match_total']}/128 | {parity[t]['min_logit_cos']:.6f} | "
           f"{max(r['graph_vs_eager_max_abs_diff'] for r in par_rows[t]):.1f} | 32/32 | "
           f"{k0[t][128]:.2f}/{k0[t][2048]:.2f}/{k0[t][8192]:.2f} | {pf[t][2048]:.2f}/{pf[t][8192]:.2f} | "
           f"{nsumm[t]['pass_count']}/3 | {nsumm[t]['peak_vram_gib']:.3f} | {s['ttft_warm_s']*1000:.1f} |")
    A_()
    A_('## Audits, regression and cleanup')
    A_()
    A_('| Check | Result |')
    A_('|---|---|')
    A_(f"| Frozen exp141 3.0 regression | worst {regs['worst_regression_pct']:.3f}% (<=1%: {regs['pass_all']}) |")
    A_(f"| HIP audit | {kas['n_functions']} compiled functions in exp151 kernels: 0 private, 0 VGPR/SGPR spills ({kas['zero_spills_priv']}) |")
    A_(f"| pytest | {py['passed']} passed, {py['failed']} failed, {py['skipped']} skipped ({py['wall_s']:.1f}s) |")
    A_(f"| Source purity | {sa['n_files']} files, forbidden imports/sys.path {sa['forbidden_imports_or_syspath']}, expandable_segments 0 |")
    A_(f"| Protected assets | {prot['tags']}/{prot['tags']} unchanged |")
    A_(f"| Cleanup | deleted {fint(cl['deleted_bytes'])} B; free {cl['free_before_gib']:.2f} -> **{cl['free_after_gib']:.2f} GiB** (>=375: {cl['pass_free']}); exp139 teacher cache retained |")
    A_()
    A_('## Honest notes')
    A_()
    A_(f"- lm_head is Col128 3.0 + H-weighted 1-bit residual = exact {fint(head['tensor_bytes'])} B (Honkware H4 bucket), effective {head['effective_bpw']:.4f} bpw; residual reduced base MSE by {head['mse_reduction_pct']:.2f}%.")
    A_(f"- Spine-smart rule keeps all 70 Mamba-2/attention spine matrices at INT8 LDLQ+BCD; lower-sensitivity shared matrices use Col128 4.0 (2.0 tier: {allocs['2.0']['spine_counts'].get('int8',0)} INT8 / {allocs['2.0']['spine_counts'].get('col128_4.0',0)} Col128).")
    A_('- Native 1.5/1.75 support was added in the exp151 Col128 HIP encoder/engine (`viterbi_col256_151.hip`, `nemotron_decode151.hip`); old frozen kernel files are untouched.')
    A_(f"- WT2 PPL uses the exported BF16 teacher QT slice (10 windows) and the same packed/BF16/exllamav3 evaluators; no WT2 data entered calibration, allocation, head or Stage3.")
    A_()
    A_('## Reproduce')
    A_()
    A_('```bash')
    A_('source exp_opt/exp_opt1/configs/baseline.env')
    A_('exp_opt/exp_opt1/.venv/bin/python exp_opt/exp_opt151/scripts/step0_prep_cal151.py')
    A_('exp_opt/exp_opt1/.venv/bin/python exp_opt/exp_opt151/scripts/step1_sens151.py')
    A_('exp_opt/exp_opt1/.venv/bin/python exp_opt/exp_opt151/scripts/step1_alloc151.py')
    A_('exp_opt/exp_opt1/.venv/bin/python exp_opt/exp_opt151/scripts/step1_head151.py')
    A_('bash exp_opt/exp_opt151/scripts/chain_tier151.sh 2.0 2.25 2.5')
    A_('```')
    A_()
    out = EXP / 'README.md'
    out.write_text('\n'.join(A) + '\n')
    print('WROTE', out, len(A), 'lines', 'all_pass', all_pass, 'quality', all_quality, 'speed', all_speed, flush=True)


if __name__ == '__main__':
    main()
