"""exp163 v1.0 Part C gate analysis from fresh durable results/*.jsonl."""
from __future__ import annotations
import os, sys, json, statistics, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt163/scripts')]
import common163 as C

TIERS = C.TIERS
CONDS = ('greedy', 'seed42', 'seed43', 'seed44', 'canonical')
DOMS = ('Coding', 'Code-Edit', 'Tools/JSON', 'Math', 'Chat/Prose')
T1 = ('seed42', 'seed43', 'seed44', 'canonical')


def mean(xs):
    return float(sum(xs) / len(xs)) if xs else 0.0


def one(rs, kind):
    return [r for r in rs if r.get('kind') == kind]


def main():
    out_path = C.RES / 'gates163.json'
    # ---- parity (lookup + dflash + auto, 128/128 each, graph-eager 0.0) ----
    par_rows = C.rows(C.RES / 'step1_parity163.jsonl')
    par_sum = {r['tier']: r for r in one(par_rows, 'parity_summary163')}
    par_mode = {}
    for t in TIERS:
        for m in ('lookup', 'dflash', 'auto'):
            rr = [r for r in one(par_rows, 'parity_mode163')
                  if r['tier'] == t and r['mode'] == m]
            par_mode[f'{t}:{m}'] = dict(
                matches=sum(int(r['matches']) for r in rr),
                total=sum(int(r['total']) for r in rr),
                prompts=len(rr),
                all_pass=bool(len(rr) == 2 and all(r['status'] == 'PASS' for r in rr)))
    par_auto_res = {r['tier']: r for r in one(par_rows, 'auto_resolution163')}
    par_gve = {r['tier']: r for r in one(par_rows, 'graph_eager163')}
    par_ok = bool(len(par_sum) == 3 and all(
        par_sum[t].get('pass_') and par_sum[t].get('matches') == 384 and
        par_sum[t].get('total') == 384 and par_sum[t].get('graph_eager_maxdiff') == 0.0 and
        par_sum[t].get('graph_vs_eager_equal') is True and
        par_mode[f'{t}:lookup']['matches'] == 128 and par_mode[f'{t}:lookup']['total'] == 128 and
        par_mode[f'{t}:dflash']['matches'] == 128 and par_mode[f'{t}:dflash']['total'] == 128 and
        par_mode[f'{t}:auto']['matches'] == 128 and par_mode[f'{t}:auto']['total'] == 128 and
        all(par_mode[f'{t}:{m}']['all_pass'] for m in ('lookup', 'dflash', 'auto')) and
        par_auto_res[t].get('resolved_spec_mode') == 'lookup' and
        float(par_auto_res[t].get('raw_post_dflash_headroom_gib', 9.0)) < 1.0
        for t in TIERS))

    # ---- FP32 parity 64/64 all 3 ----
    fp_rows = C.rows(C.RES / 'step1_fp32_parity163.jsonl')
    fp_sum = {r['tier']: r for r in one(fp_rows, 'parity_summary163_fp32')}
    fp_ok = bool(len(fp_sum) == 3 and all(
        fp_sum[t].get('status') == 'PASS' and fp_sum[t].get('matches') == 64 and
        fp_sum[t].get('total_tokens') == 64 and float(fp_sum[t].get('min_cos', 0.0)) >= 0.99999
        for t in TIERS))

    # ---- matched-suite spec benchmark ----
    sb_rows = C.rows(C.RES / 'step2_bench_spec163.jsonl')
    brow = one(sb_rows, 'bench_spec163')
    b = {}
    counts = {}
    for t in TIERS:
        for m in ('k0', 'lookup', 'dflash', 'auto'):
            for c in CONDS:
                rr = [r for r in brow if r['tier'] == t and r['spec_mode'] == m and r['condition'] == c]
                counts[f'{t}:{m}:{c}'] = len(rr)
                if len(rr) != len(DOMS):
                    continue
                ce = [r for r in rr if r['domain'] == 'Code-Edit'][0]
                b[(t, m, c)] = dict(
                    overall=mean([r['tok_s_req'] for r in rr]),
                    domains={r['domain']: r['tok_s_req'] for r in rr},
                    ce=ce['tok_s_req'], ce_copy=bool(ce['copy_prefix']),
                    dyn=max(float(r['dyn_t1_gib']) for r in rr),
                    peak=max(float(r['peak_reserved_gib']) for r in rr),
                    rss=max(float(r['rss_gib']) for r in rr),
                    t3_zero=all(bool(r['t3_zero']) for r in rr),
                    requested=set(str(r.get('requested_spec_mode')) for r in rr),
                    resolved=set(str(r.get('resolved_spec_mode')) for r in rr),
                    lookup_enabled=all(bool(r.get('lookup_enabled')) for r in rr),
                    dflash_loaded_any=any(bool(r.get('dflash_loaded')) for r in rr),
                    raw=[r.get('raw_post_dflash_headroom_gib') for r in rr])
    bench_complete = bool(len(brow) == 300 and all(v == 5 for v in counts.values()))
    auto_res_rows = {r['tier']: r for r in one(sb_rows, 'bench_auto_resolution163')}
    auto_res_ok = bool(len(auto_res_rows) == 3 and all(
        auto_res_rows[t].get('requested_spec_mode') == 'auto' and
        auto_res_rows[t].get('resolved_spec_mode') == 'lookup' and
        float(auto_res_rows[t].get('raw_post_dflash_headroom_gib', 9.0)) < 1.0 and
        bool(auto_res_rows[t].get('lookup_enabled')) and
        not bool(auto_res_rows[t].get('dflash_loaded'))
        for t in TIERS))

    auto_gate = {}
    for t in TIERS:
        ck = b[(t, 'k0', 'canonical')]['overall']
        ca = b[(t, 'auto', 'canonical')]['overall']
        mk = statistics.median(b[(t, 'k0', c)]['overall'] for c in T1)
        ma = statistics.median(b[(t, 'auto', c)]['overall'] for c in T1)
        ratios = {c: b[(t, 'auto', c)]['overall'] / max(b[(t, 'k0', c)]['overall'], 1e-9)
                  for c in CONDS}
        # per-domain ratio diagnostics across conditions
        dom_ratios = {}
        for d in DOMS:
            dom_ratios[d] = {c: b[(t, 'auto', c)]['domains'][d] /
                                max(b[(t, 'k0', c)]['domains'][d], 1e-9) for c in CONDS}
        min_dom_ratio = min(min(v.values()) for v in dom_ratios.values())
        auto_gate[t] = dict(
            k0_canon=round(ck, 3), auto_canon=round(ca, 3),
            k0_med=round(mk, 3), auto_med=round(ma, 3),
            strict_canon=bool(ca >= ck), strict_med=bool(ma >= mk),
            cond_ratios={c: round(v, 5) for c, v in ratios.items()},
            min_cond_ratio=round(min(ratios.values()), 5),
            tolerance_995=bool(min(ratios.values()) >= 0.995),
            min_domain_cond_ratio=round(float(min_dom_ratio), 5),
            auto_canon_ce=round(b[(t, 'auto', 'canonical')]['ce'], 2),
            auto_resolved=sorted(set().union(*[b[(t, 'auto', c)]['resolved'] for c in CONDS])),
            auto_requested=sorted(set().union(*[b[(t, 'auto', c)]['requested'] for c in CONDS])))
    auto_speed_ok = bool(bench_complete and auto_res_ok and all(
        auto_gate[t]['strict_canon'] and auto_gate[t]['strict_med'] and
        auto_gate[t]['tolerance_995'] and
        auto_gate[t]['auto_resolved'] == ['lookup'] and
        auto_gate[t]['auto_requested'] == ['auto']
        for t in TIERS))
    spec_peaks = [b[(t, m, c)]['peak'] for t in TIERS
                  for m in ('lookup', 'dflash', 'auto') for c in CONDS if (t, m, c) in b]
    spec_peak_max = max(spec_peaks) if spec_peaks else 0.0
    spec_t3_zero = all(b[(t, m, c)]['t3_zero'] for t in TIERS
                       for m in ('lookup', 'dflash', 'auto') for c in CONDS if (t, m, c) in b)
    spec_peak_ok = bool(bench_complete and spec_peak_max <= 14.800 and spec_t3_zero)

    # explicit 3.00 dflash: peak <=14.800, canonical Code-Edit >=150
    df300_peak = max(b[('3.00', 'dflash', c)]['peak'] for c in CONDS) if ('3.00', 'dflash', 'canonical') in b else 9.0
    df300_ce = b[('3.00', 'dflash', 'canonical')]['ce'] if ('3.00', 'dflash', 'canonical') in b else 0.0
    df300_resolved = sorted(set().union(*[b[('3.00', 'dflash', c)]['resolved'] for c in CONDS])) if ('3.00', 'dflash', 'canonical') in b else []
    df300_ok = bool(('3.00', 'dflash', 'canonical') in b and df300_peak <= 14.800 and
                    df300_ce >= 150.0 and df300_resolved == ['dflash'])

    # ---- core engine K0/prefill benchmarks ----
    core_rows = C.rows(C.RES / 'step3_bench163.jsonl')
    core_sum = {r['tier']: r for r in one(core_rows, 'bench_summary163')}
    core_ok = bool(len(core_sum) >= 4 and all(
        core_sum[t]['k0_min'] >= (75.0 if t == '2.50' else 65.0) and
        core_sum[t]['prefill2k_tok_s'] >= 1350.0 and
        core_sum[t]['peak_reserved_gib'] <= 14.80 and
        core_sum[t]['rss_gib'] <= 27.0 and
        bool(core_sum[t]['t3_zero']) and
        float(core_sum[t].get('graph_eager_maxdiff') or 0.0) == 0.0
        for t in TIERS) and 'v146' in core_sum)
    v146_ok = bool('v146' in core_sum and core_sum['v146']['k0']['128'] >= 88.0 and
                   core_sum['v146']['k0']['8192'] >= 78.0)

    # ---- 32K NIAH ----
    n_rows = C.rows(C.RES / 'step4_niah163.jsonl')
    niah = {}
    for t in TIERS:
        rr = [r for r in one(n_rows, 'niah163') if r['tier'] == t]
        niah[t] = rr[-1] if rr else None
    niah_ok = bool(len(niah) == 3 and all(niah[t] and niah[t].get('status') == 'PASS' for t in TIERS))

    # ---- live serving ----
    l_rows = C.rows(C.RES / 'step5_live_serving163.jsonl')
    l_tests = one(l_rows, 'live_serving_test163')
    l_sum = one(l_rows, 'live_serving_summary163')
    live_auto_health = {}
    for t in TIERS:
        hr = [r for r in l_tests if r.get('tier') == t and r.get('test') == 'health_auto_raw_headroom_lookup']
        live_auto_health[t] = hr[-1]['health'] if hr else None
    live_auto_ok = all(
        live_auto_health[t] and
        live_auto_health[t].get('requested_spec_mode') == 'auto' and
        live_auto_health[t].get('resolved_spec_mode') == 'lookup' and
        live_auto_health[t].get('raw_post_dflash_headroom_gib') is not None and
        float(live_auto_health[t]['raw_post_dflash_headroom_gib']) < 1.0 and
        live_auto_health[t].get('lookup_enabled') is True and
        live_auto_health[t].get('dflash_loaded') is False
        for t in TIERS)
    live_df_ok = any(
        r.get('tier') == '3.00' and r.get('test') == 'dflash_smoke_health' and r.get('pass_')
        for r in l_tests) and any(
        r.get('tier') == '3.00' and r.get('test') == 'dflash_smoke_chat_http200' and r.get('pass_')
        for r in l_tests) and any(
        r.get('tier') == '3.00' and r.get('test') == 'dflash_smoke_health_after' and r.get('pass_')
        for r in l_tests)
    live_parallel_ok = all(any(
        r.get('tier') == t and r.get('test') == 'parallel_tool_calls_followup' and r.get('pass_')
        for r in l_tests) for t in TIERS)
    live_ok = bool(l_sum and l_sum[-1].get('pass_all') and len(l_tests) >= 24 and
                   all(r.get('pass_') for r in l_tests) and live_auto_ok and
                   live_df_ok and live_parallel_ok)

    # ---- CLI audit (optional result; required for Part B) ----
    cli_rows = C.rows(C.RES / 'step5b_cli163.jsonl')
    cli_tests = one(cli_rows, 'cli_audit163')
    cli_sum = one(cli_rows, 'cli_audit_summary163')
    cli_ok = bool(cli_sum and cli_sum[-1].get('pass_all') and len(cli_tests) >= 5 and
                  all(r.get('pass_') for r in cli_tests))

    # ---- HIP kernel audit ----
    k_rows = C.rows(C.RES / 'step6_kernel_audit163.jsonl')
    k_glob = one(k_rows, 'resource_global_summary163')
    k_glob = k_glob[-1] if k_glob else {}
    k_ok = bool(k_glob.get('all_ok') and k_glob.get('zero_spills_priv') and
                int(k_glob.get('n_functions', 0)) == 1440)

    # ---- protected + exp162/exp153 read-only checks ----
    p_rows = C.rows(C.RES / 'step7_protected163.jsonl')
    p_sum = one(p_rows, 'protected_summary163')
    p_sum = p_sum[-1] if p_sum else {}
    prot_ok = bool(p_sum.get('tags') == 19 and p_sum.get('all_unchanged') and
                   p_sum.get('dflash_extra_ok') and p_sum.get('exp162_ckpts_ok') and
                   p_sum.get('v146_metadata_ok') and p_sum.get('dflash_metadata_ok') and
                   p_sum.get('all_ok'))
    ckpt_verify = {r['tier']: r for r in one(p_rows, 'exp162_ckpt_verify163')}

    # ---- full pytest ----
    pt_rows = C.rows(C.RES / 'step8_pytest163.jsonl')
    pt = one(pt_rows, 'pytest163')
    pt = pt[-1] if pt else {}
    pytest_ok = bool(pt.get('pass_all') and pt.get('rc') == 0 and pt.get('failed') == 0)

    # ---- source audit ----
    s_rows = C.rows(C.RES / 'step9_source_audit163.jsonl')
    sa = one(s_rows, 'source_audit163')
    sa = sa[-1] if sa else {}
    source_ok = bool(sa.get('pass_all') and sa.get('zero_forbidden') and
                     sa.get('forbidden_imports_or_syspath') == 0 and
                     sa.get('safe_loader_zero_torch_load') and sa.get('zero_pt_files') and
                     sa.get('streams_le_2') and sa.get('disk_free_over_280gib'))

    # ---- cleanup / disk ----
    c_rows = C.rows(C.RES / 'step10_cleanup163.jsonl')
    cl = one(c_rows, 'cleanup163')
    cl = cl[-1] if cl else {}
    cleanup_ok = bool(cl.get('pass_all') and cl.get('disk_free_after_gib', 0) >= 280.0 and
                      cl.get('zero_pt_files') and cl.get('exp162_ckpt_present'))

    # ---- quality (locked exp162 report, read-only reference) ----
    comp_rows = C.rows(C.ROOT / 'exp_opt/exp_opt162/results/step3_compare162.jsonl')
    comp = [r for r in comp_rows if r.get('kind') == 'compare162'][-1]
    quality = {}
    for t in TIERS:
        k = 'welq' + C.TAG[t]
        r = comp['models'][k]
        quality[t] = dict(
            bytes=r['bytes'], label=r['label'],
            overall=r['overall'], wt2=r['wt2'])
    ref = {k: comp['models'][k] for k in ('v146', 'sc260', 'sc312', 'ab302')}

    checks = dict(
        parity=par_ok, fp32_parity=fp_ok, auto_speed=auto_speed_ok,
        spec_peak=spec_peak_ok, explicit_300_dflash=df300_ok,
        core_engine=core_ok, v146_regression=v146_ok, niah_32k=niah_ok,
        live_serving=live_ok, cli_audit=cli_ok, hip_kernel_audit=k_ok,
        protected_assets=prot_ok, pytest=pytest_ok, source_audit=source_ok,
        cleanup_disk=cleanup_ok,
    )
    all_ok = bool(all(checks.values()))
    result = dict(
        kind='gates163', timestamp_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        checks=checks, pass_all=all_ok,
        parity=dict(ok=par_ok, summaries=par_sum, modes=par_mode,
                    auto_resolution=par_auto_res, graph_eager=par_gve),
        fp32_parity=dict(ok=fp_ok, summaries=fp_sum),
        spec_bench=dict(ok=auto_speed_ok, complete=bench_complete, n_rows=len(brow),
                        auto_resolution=auto_res_rows, auto_resolution_ok=auto_res_ok,
                        auto_gate=auto_gate, t3_zero=spec_t3_zero,
                        peak_max_gib=round(spec_peak_max, 4), peak_ok=spec_peak_ok,
                        explicit_300_dflash=dict(peak_gib=round(df300_peak, 4),
                                                 canonical_ce=round(df300_ce, 2),
                                                 resolved=df300_resolved, ok=df300_ok)),
        core=dict(ok=core_ok, v146_ok=v146_ok, summaries=core_sum),
        niah=dict(ok=niah_ok, per_tier={t: niah[t] for t in TIERS}),
        live=dict(ok=live_ok, n_tests=len(l_tests), auto_ok=live_auto_ok,
                  dflash_smoke_ok=live_df_ok, parallel_tools_ok=live_parallel_ok,
                  auto_health=live_auto_health),
        cli=dict(ok=cli_ok, tests=cli_tests),
        kernel_audit=dict(ok=k_ok, summary=k_glob),
        protected=dict(ok=prot_ok, summary=p_sum, ckpt_verify=ckpt_verify),
        pytest=dict(ok=pytest_ok, summary=pt),
        source=dict(ok=source_ok, summary=sa),
        cleanup=dict(ok=cleanup_ok, summary=cl),
        quality=dict(locked_exp162=True, tiers=quality, references=ref),
    )
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print('GATES163', 'PASS' if all_ok else 'FAIL')
    for k, v in checks.items():
        print(f'  {k}: {"PASS" if v else "FAIL"}')
    if not all_ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
