"""exp166 Part D gate analysis from fresh cross-family results."""
from __future__ import annotations
import os, sys, json, statistics, time, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt166/scripts')]
import common166 as C


def one(rows, kind):
    return [r for r in rows if r.get('kind') == kind]


def mean(xs):
    return float(sum(xs) / len(xs)) if xs else 0.0


def main():
    gates = {}
    # ---------------- NemoChonk ----------------
    nrows = C.rows(C.RES / 'step1_nemo166.jsonl')
    par = {r['tier']: r for r in one(nrows, 'nemo_parity_summary166')}
    gve = {r['tier']: r for r in one(nrows, 'nemo_gve166')}
    auto = {r['tier']: r for r in one(nrows, 'nemo_auto166')}
    par_ok = bool(len(par) == 3 and all(
        par[t].get('pass_') and par[t].get('matches') == 384 and par[t].get('total') == 384 and
        par[t].get('graph_eager_maxdiff') == 0.0 and par[t].get('graph_vs_eager_equal') is True
        for t in C.NEMO_TIERS) and len(gve) == 3 and all(
        gve[t].get('exact_equal') and gve[t].get('max_abs_diff') == 0.0 for t in C.NEMO_TIERS))
    # per-mode parity rows
    pmode = {}
    for t in C.NEMO_TIERS:
        for m in ('lookup', 'dflash', 'auto'):
            rr = [r for r in one(nrows, 'nemo_parity166') if r['tier'] == t and r['mode'] == m]
            pmode[f'{t}:{m}'] = dict(matches=sum(int(r['matches']) for r in rr),
                                     total=sum(int(r['total']) for r in rr),
                                     all_pass=bool(len(rr) == 2 and all(r['status'] == 'PASS' for r in rr)))
    par_ok = par_ok and all(v['matches'] == 128 and v['total'] == 128 and v['all_pass'] for v in pmode.values())
    bench_rows = one(nrows, 'nemo_bench166')
    conds = ('seed42', 'seed43', 'seed44', 'canonical')
    doms = ('Coding', 'Code-Edit', 'Tools/JSON', 'Math', 'Chat/Prose')
    b = {}
    for t in C.NEMO_TIERS:
        for m in ('k0', 'auto'):
            for c in conds:
                rr = [r for r in bench_rows if r['tier'] == t and r['spec_mode'] == m and r['condition'] == c]
                if len(rr) == 5:
                    b[(t, m, c)] = dict(overall=mean([r['tok_s_req'] for r in rr]),
                                        peak=max(float(r['peak_reserved_gib']) for r in rr),
                                        t3_zero=all(bool(r['t3_zero']) for r in rr),
                                        requested=set(str(r.get('requested_spec_mode')) for r in rr if m == 'auto'),
                                        resolved=set(str(r.get('resolved_spec_mode')) for r in rr if m == 'auto'),
                                        lookup=all(bool(r.get('lookup_enabled')) for r in rr if m == 'auto'),
                                        dflash=any(bool(r.get('dflash_loaded')) for r in rr if m == 'auto'),
                                        raw=[float(r.get('raw_post_dflash_headroom_gib', 9.0)) for r in rr if m == 'auto'])
    auto_gate = {}
    bench_complete = all((t, m, c) in b for t in C.NEMO_TIERS for m in ('k0', 'auto') for c in conds)
    for t in C.NEMO_TIERS:
        if not all((t, m, c) in b for m in ('k0', 'auto') for c in conds):
            continue
        kc = b[(t, 'k0', 'canonical')]['overall']; ac = b[(t, 'auto', 'canonical')]['overall']
        mk = statistics.median(b[(t, 'k0', c)]['overall'] for c in conds)
        ma = statistics.median(b[(t, 'auto', c)]['overall'] for c in conds)
        ratios = {c: b[(t, 'auto', c)]['overall'] / max(b[(t, 'k0', c)]['overall'], 1e-9) for c in conds}
        auto_gate[t] = dict(k0_canon=round(kc, 3), auto_canon=round(ac, 3),
                            k0_med=round(mk, 3), auto_med=round(ma, 3),
                            strict_canon=bool(ac >= kc), strict_med=bool(ma >= mk),
                            min_ratio=round(min(ratios.values()), 5),
                            ratios={k: round(v, 5) for k, v in ratios.items()})
    spec_peaks = [b[(t, m, c)]['peak'] for t in C.NEMO_TIERS for m in ('auto',) for c in conds if (t, m, c) in b]
    spec_peak_ok = bool(bench_complete and max(spec_peaks or [9.0]) <= 14.800 and
                        all(b[(t, 'auto', c)]['t3_zero'] for t in C.NEMO_TIERS for c in conds if (t, 'auto', c) in b))
    auto_speed_ok = bool(bench_complete and all(
        auto_gate[t]['strict_canon'] and auto_gate[t]['strict_med'] for t in C.NEMO_TIERS) and
        all(b[(t, 'auto', c)]['resolved'] == {'lookup'} and b[(t, 'auto', c)]['requested'] == {'auto'}
            and b[(t, 'auto', c)]['lookup'] and not b[(t, 'auto', c)]['dflash']
            and max(b[(t, 'auto', c)]['raw'] or [9.0]) < 1.0
            for t in C.NEMO_TIERS for c in conds if (t, 'auto', c) in b))
    df300 = [r for r in one(nrows, 'nemo_dflash300_166')]
    df300 = df300[-1] if df300 else None
    df300_ok = bool(df300 and df300.get('peak_reserved_gib', 99) <= 14.800 and
                    df300.get('tok_s_req', 0) >= 150.0 and
                    df300.get('resolved_spec_mode') == 'dflash' and
                    bool(df300.get('lookup_enabled')) and bool(df300.get('copy_prefix')))
    core_rows = one(nrows, 'nemo_core166')
    core = {}
    for r in core_rows:
        core.setdefault(r['tier'], {})[int(r['ctx'])] = r
    core_ok = True; core_details = {}
    for t, thr in (('2.50', 75.0), ('2.80', 65.0), ('3.00', 65.0)):
        cr = core.get(t, {})
        vals = [cr.get(ctx, {}).get('tok_s', 0.0) for ctx in (128, 2048, 8192)]
        pk = max(cr.get(ctx, {}).get('peak_reserved_gib', 99.0) for ctx in (128, 2048, 8192)) if cr else 99.0
        pf_rows = [r for r in one(nrows, 'nemo_prefill2k166') if r.get('tier') == t]
        pf_rows_core = [r for r in pf_rows if r.get('stage') == 'core']
        if pf_rows_core:
            pf = max(r['tok_s'] for r in pf_rows_core)
        elif pf_rows:
            pf = max(r['tok_s'] for r in pf_rows)
        else:
            pf = cr.get(2048, {}).get('prefill_tok_s', 0.0)
        t3 = all(cr.get(ctx, {}).get('t3_zero', False) for ctx in (128, 2048, 8192)) if cr else False
        ok = bool(len(vals) == 3 and min(vals) >= thr and pk <= 14.800 and t3 and pf >= 1350.0)
        core_details[t] = dict(vals=vals, min=min(vals), peak=pk, prefill2k=pf, t3_zero=t3, thr=thr, ok=ok)
        core_ok = core_ok and ok
    v1 = core.get('v146', {})
    v146_ok = bool(v1.get(128, {}).get('tok_s', 0) >= 88.0 and v1.get(8192, {}).get('tok_s', 0) >= 78.0)
    gates['nemo'] = dict(parity_pass=bool(par_ok), mode_parity=pmode,
                         bench_complete=bool(bench_complete), auto_gate=auto_gate,
                         auto_speed_pass=bool(auto_speed_ok), spec_peak_pass=bool(spec_peak_ok),
                         spec_peak_max=round(max(spec_peaks), 4) if spec_peaks else None,
                         explicit_300_dflash=df300, explicit_300_dflash_pass=bool(df300_ok),
                         core=core_details, core_pass=bool(core_ok), v146=v1, v146_pass=bool(v146_ok))

    # ---------------- Cascade-3 ----------------
    crows = C.rows(C.RES / 'step2_cascade166.jsonl')
    csum = {r['tier']: r for r in one(crows, 'cas_summary166')}
    csrc = {r['tier']: r for r in one(crows, 'cas_source166')}
    cgve = [r for r in one(crows, 'cas_gve166')]
    cpar = {t: {} for t in C.CAS_TIERS}
    for r in one(crows, 'cas_parity166'):
        cpar.setdefault(r['tier'], {})[r['mode']] = r
    ck0 = {t: {int(r['ctx']): r for r in one(crows, 'cas_k0_166') if r['tier'] == t} for t in C.CAS_TIERS}
    cas_thr = {'2.0': 124.0, '2.25': 122.0, '2.5': 120.0}
    cas_details = {}
    cas_ok = True
    gve_ok = bool(len(cgve) >= 18 and all(r.get('pass_') for r in cgve) and
                  {r['tier'] for r in cgve} == set(C.CAS_TIERS))
    for t in C.CAS_TIERS:
        k = ck0.get(t, {})
        vals = [k.get(ctx, {}).get('tok_s', 0.0) for ctx in (128, 2048, 8192)]
        peak = max((r.get('peak_reserved_gib', 99.0) for r in k.values()), default=99.0)
        t3 = all(bool(r.get('t3_zero')) for r in k.values()) if k else False
        par_t = cpar.get(t, {})
        ok = bool(csrc.get(t, {}).get('pass_') and csum.get(t, {}).get('parity_128') and
                  csum.get(t, {}).get('parity_pass') and par_t.get('lookup', {}).get('match_full') and
                  par_t.get('auto', {}).get('match_full') and
                  len(vals) == 3 and min(vals) >= cas_thr[t] and peak <= 14.80 and t3)
        cas_details[t] = dict(k0_vals=vals, k0_min=min(vals), peak=peak, t3_zero=t3,
                              parity=par_t, source=csrc.get(t), thr=cas_thr[t], ok=ok)
        cas_ok = cas_ok and ok
    gates['cascade'] = dict(source_gve_pass=bool(gve_ok), tiers=cas_details,
                            pass_all=bool(cas_ok and gve_ok))

    # ---------------- Muse-Glimmer ----------------
    ml = C.rows(C.RES / 'muse_lossless166.jsonl')
    mg = one(ml, 'greedy_parity165')
    mmc = one(ml, 'lossless_mc165')
    msf = one(ml, 'support_filter_check165')
    mlc = C.rows(C.RES / 'muse_longctx166.jsonl')
    lrows = one(mlc, 'longctx_parity165')
    lsum = one(mlc, 'longctx_summary165')
    mrp = C.rows(C.RES / 'muse_mr_parity166.jsonl')
    mr = one(mrp, 'mr_parity_summary165')
    staged = one(mrp, 'staged_m16_parity165')
    mr_glob = one(mrp, 'mr_parity_summary_global165')
    mr_ok = bool(len(mr) == 2 and all(r['pass_all'] for r in mr) and
                 {int(r['MR']) for r in mr} == {8, 16} and
                 all(r['tok_match'] == r['positions'] for r in mr) and
                 min(float(r['min_cos']) for r in mr) >= 0.99999 and
                 len(staged) >= 4 and all(r['pass_all'] for r in staged) and
                 mr_glob and mr_glob[-1]['pass_all'])
    muse_lossless_ok = bool(len(mg) == 5 and all(r['pass_256'] for r in mg) and
                            {r['mode'] for r in mg} == {'lookup','dflash_m8','dflash_m16','dflash_dspark_m16','auto'} and
                            len(mmc) == 5 and all(r['pass_all'] for r in mmc) and
                            max(float(r['tv']) for r in mmc) <= 0.03 and
                            len(msf) >= 1 and all(r['pass_all'] for r in msf) and
                            len(lrows) == 5 and all(r['pass_exact'] and r['match'] == 64 for r in lrows) and
                            lsum and lsum[-1]['pass_all'])
    mreal = C.rows(C.RES / 'muse_real166.jsonl')
    mr_t = {}
    for temp in ('T0', 'T1.0'):
        for mode in ('k0', 'auto'):
            rr = [r for r in one(mreal, 'bench_real_agg165') if r['temp'] == temp and r['mode'] == mode and r['domain'] == 'Overall']
            if rr:
                mr_t[(temp, mode)] = rr[-1]
    real_ok = bool(('T0','auto') in mr_t and ('T0','k0') in mr_t and ('T1.0','auto') in mr_t and ('T1.0','k0') in mr_t and
                   mr_t[('T0','auto')]['tok_s_req'] >= 50.0 and
                   mr_t[('T1.0','auto')]['tok_s_req'] >= 50.0 and
                   mr_t[('T0','auto')]['tok_s_req'] >= mr_t[('T0','k0')]['tok_s_req'] * 1.15 and
                   mr_t[('T1.0','auto')]['tok_s_req'] >= mr_t[('T1.0','k0')]['tok_s_req'] * 1.15 and
                   mr_t[('T1.0','auto')]['tok_s'] >= mr_t[('T1.0','k0')]['tok_s'] * 1.15)
    mcopy = C.rows(C.RES / 'muse_copy166.jsonl')
    mc = {r['temp']: r for r in one(mcopy, 'bench_copy165') if r['mode'] == 'auto'}
    mcs = one(mcopy, 'bench_copy_summary165')
    copy_ok = bool('T0' in mc and 'T1.0' in mc and mc['T0']['tok_s_req'] >= 150.0 and
                   mc['T1.0']['tok_s_req'] >= 100.0 and mc['T1.0']['tok_s'] >= 105.0)
    mkv = C.rows(C.RES / 'muse_kv166.jsonl')
    kv = one(mkv, 'kv64k165')
    kv_ok = bool(kv and kv[-1]['pass_le_14_8GiB'])
    gates['muse'] = dict(lossless_pass=bool(muse_lossless_ok), mr_staged_pass=bool(mr_ok),
                         real_gate=dict(rows={f'{k[0]}:{k[1]}': {kk: v.get(kk) for kk in ('tok_s_req','tok_s','tau')} for k, v in mr_t.items()}, pass_=real_ok),
                         copy_gate=dict(rows={t: {kk: mc[t].get(kk) for kk in ('tok_s_req','tok_s','tau')} for t in mc}, pass_=copy_ok),
                         kv64k=kv[-1] if kv else None, kv64k_pass=bool(kv_ok),
                         pass_all=bool(muse_lossless_ok and mr_ok and real_ok and copy_ok and kv_ok))

    # ---------------- servers / CLI ----------------
    srows = C.rows(C.RES / 'step3_servers_cli166.jsonl')
    srv = one(srows, 'server166')
    srv_sum = one(srows, 'servers_cli_summary166')
    cli_ver = one(srows, 'cli_version166')
    cli_info = one(srows, 'cli_info166')
    cli_run = one(srows, 'cli_run166')
    cli_bench = one(srows, 'cli_bench166')
    servers_ok = bool(len(srv) == 3 and all(r.get('pass_all') and not r.get('missing_fields') for r in srv) and
                      {r['family'] for r in srv} == {'nemochonk', 'nemotron_h', 'muse_glimmer_dense'} and
                      srv_sum and srv_sum[-1]['pass_all'] and
                      all(r.get('ok') for r in cli_ver + cli_info + cli_run + cli_bench) and
                      len(cli_info) == 7 and len(cli_run) == 3 and len(cli_bench) == 3)
    gates['servers_cli'] = dict(n_servers=len(srv), n_info=len(cli_info), n_run=len(cli_run),
                                n_bench=len(cli_bench), servers=[{k: r.get(k) for k in
                                ('family','privacy' if False else 'schema_ok','pass_all','ready_s')} for r in srv],
                                cli_pass=all(r.get('ok') for r in cli_ver + cli_info + cli_run + cli_bench),
                                pass_all=bool(servers_ok))

    # ---------------- audits ----------------
    sa = C.rows(C.RES / 'step4_source_audit166.jsonl')
    sa = sa[-1] if sa else {}
    gates['source_audit'] = dict(pass_all=bool(sa.get('pass_all')), summary=sa)
    pt = C.rows(C.RES / 'step4_protected166.jsonl')
    ptsum = one(pt, 'protected_summary163')
    ptsum = ptsum[-1] if ptsum else {}
    gates['protected'] = dict(pass_all=bool(ptsum.get('all_ok') and ptsum.get('exp162_ckpts_ok') and
                                           ptsum.get('dflash_metadata_ok') and ptsum.get('v146_metadata_ok')),
                              summary=ptsum)
    pyr = C.rows(C.RES / 'step5_pytest166.jsonl')
    py = one(pyr, 'pytest166')
    py = py[-1] if py else {}
    gates['pytest'] = dict(pass_all=bool(py.get('pass_all') and py.get('failed') == 0),
                           summary=py)
    krows = C.rows(ROOT / 'exp_opt/exp_opt165/results/step4_kernel_audit165.jsonl')
    ksum = one(krows, 'resource_global_summary165')
    ksum = ksum[-1] if ksum else {}
    gates['kernel_audit'] = dict(pass_all=bool(ksum.get('zero_spills_priv') and ksum.get('all_ok') and
                                               sa.get('kernel_audit_source_unchanged')),
                                 summary=ksum)
    # manifest base checksum checks
    man = json.loads((C.RES / 'v1_0_manifest.json').read_text()) if (C.RES / 'v1_0_manifest.json').exists() else {}
    gates['manifest_checks'] = dict(pass_all=bool((man.get('checks') or {}).get('all_checksums_ok')),
                                    checks=man.get('checks'), disk_free_gib=man.get('disk_free_gib'))
    # manifest currently might be base or finalized; if finalized checks are under gates? keep base checks
    checks = {
        'nemo_parity': gates['nemo']['parity_pass'],
        'nemo_auto_speed': gates['nemo']['auto_speed_pass'],
        'nemo_spec_peak': gates['nemo']['spec_peak_pass'],
        'nemo_explicit_300_dflash': gates['nemo']['explicit_300_dflash_pass'],
        'nemo_core': gates['nemo']['core_pass'],
        'nemo_v146': gates['nemo']['v146_pass'],
        'cascade': gates['cascade']['pass_all'],
        'muse': gates['muse']['pass_all'],
        'servers_cli': gates['servers_cli']['pass_all'],
        'source_audit': gates['source_audit']['pass_all'],
        'protected': gates['protected']['pass_all'],
        'pytest': gates['pytest']['pass_all'],
        'kernel_audit': gates['kernel_audit']['pass_all'],
        'manifest_checks': gates['manifest_checks']['pass_all'],
    }
    gates['checks'] = checks
    gates['pass_all'] = bool(all(checks.values()))
    gates['generated_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    out = C.RES / 'gates166.json'
    out.write_text(json.dumps(gates, indent=2, sort_keys=True) + '\n')
    print('GATES166', 'PASS' if gates['pass_all'] else 'FAIL', json.dumps(checks, sort_keys=True), flush=True)
    if not gates['pass_all']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
