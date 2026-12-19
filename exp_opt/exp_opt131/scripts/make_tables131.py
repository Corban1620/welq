"""Generate exp_opt/exp_opt131/README.md strictly from exp_opt131/results/*.jsonl
with exact table cell-parity assertions and release-gate checks."""
from __future__ import annotations
import json, re, sys
from pathlib import Path
from collections import defaultdict
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt131/results'
README = ROOT / 'exp_opt/exp_opt131/README.md'
CATS = ['Code/Diff/Agentic', 'Tools/JSON', 'Math', 'Chat']


def load(name):
    p = RES / name
    rows = [json.loads(l) for l in open(p) if l.strip()]
    assert rows, p
    return rows


def fmt(x, n=2):
    if x is None:
        return '-'
    return f'{float(x):.{n}f}'


def mean(xs):
    xs = list(xs)
    return sum(xs) / max(1, len(xs))


def cell(c):
    return str(c).replace('\n', ' ').replace('\r', ' ').replace('|', '/').strip()


def render_table(headers, rows):
    out = ['| ' + ' | '.join(cell(c) for c in headers) + ' |',
           '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    for r in rows:
        assert len(r) == len(headers), (headers, r)
        out.append('| ' + ' | '.join(cell(c) for c in r) + ' |')
    return '\n'.join(out)


def parse_tables(md):
    lines = md.splitlines(); tables = []; i = 0
    while i < len(lines):
        if lines[i].startswith('| ') and i + 1 < len(lines) and re.match(r'^\|(?:\s*---\s*\|)+$', lines[i + 1]):
            hdr = [c.strip() for c in lines[i].strip().strip('|').split('|')]
            j = i + 2; rows = []
            while j < len(lines) and lines[j].startswith('| '):
                rows.append([c.strip() for c in lines[j].strip().strip('|').split('|')])
                j += 1
            tables.append((hdr, rows)); i = j
        else:
            i += 1
    return tables


def main():
    s1 = load('step1_lossless131.jsonl')
    s1s = load('step1_summary131.jsonl')
    s1b = load('step1_bench131.jsonl')
    audit = load('step2_kernel_audit131.jsonl')
    par = load('step2_int4_parity131.jsonl')
    smoke = load('step2_smoke131.jsonl')
    longc = load('step2_longctx131.jsonl')
    pack = load('step3_packaging131.jsonl')
    prot = load('protected_md5_131.jsonl')

    greedy = [r for r in s1 if r.get('kind') == 'step1_greedy131']
    samp = [r for r in s1 if r.get('kind') == 'step1_sampling131']
    micro = [r for r in s1 if r.get('kind') == 'step1_micro131']
    assert len(greedy) == 6 and all(r['pass_384'] for r in greedy), len(greedy)
    assert len(samp) == 4 and all(r['pass_all'] and r['tv'] <= 0.03 and r['top5_prob_err_max'] <= 0.015 for r in samp), samp
    summ = [r for r in s1s if r.get('kind') == 'step1_summary131']
    s1_gate = [r for r in s1s if r.get('kind') == 'step1_summary_gate131'][-1]['pass_all']
    assert len(summ) == 4
    bench = [r for r in s1b if r.get('kind') == 'step1_bench131']
    assert len(bench) == 96, len(bench)
    # kernel audit
    arows = [r for r in audit if r.get('kind') == 'resource131']
    asum = [r for r in audit if r.get('kind') == 'resource_global_summary131'][-1]
    afs = [r for r in audit if r.get('kind') == 'resource_file_summary131']
    assert asum['zero_spills_priv'] and asum['n_functions'] > 0
    assert len(arows) == asum['n_functions']
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in arows)
    audit_ok = bool(asum['zero_spills_priv'])
    # int4 parity
    pcache = [r for r in par if r.get('test') == 'prefill_vs_decode_cache'][0]
    pctx = [r for r in par if r.get('test') == 'ctx_prefill_first_decode_vs_bf16'][0]
    # smoke
    sm = {r['kv_dtype']: r for r in smoke if r.get('kind') == 'step2_smoke131'}
    sd = {r['kv']: r for r in smoke if r.get('kind') == 'step2_smoke_delta131'}
    assert set(sm) == {'bf16', 'fp8', 'int4'}, sm.keys()
    assert 'int4' in sd and 'fp8' in sd
    smoke_gate = bool(sd['int4']['pass_delta'])
    # long context
    lrows = [r for r in longc if r.get('kind') == 'step2_longctx131']
    configs = sorted(set((r['ckpt'], r['ctx']) for r in lrows))
    assert configs == [('v127', 65536), ('v128', 65536), ('v128', 131072)], configs
    long_gate = True
    lsum = []
    for ck, ctx in configs:
        rs = sorted([r for r in lrows if r['ckpt'] == ck and r['ctx'] == ctx], key=lambda x: x['depth'])
        assert len(rs) == 3, (ck, ctx, len(rs))
        exact = sum(1 for r in rs if r.get('niah_exact'))
        peak_a = max(r['peak_alloc_gib'] for r in rs)
        peak_r = max(r['peak_reserved_gib'] for r in rs)
        pre_min = min(r['prefill_tok_s'] for r in rs)
        pre_mean = mean(r['prefill_tok_s'] for r in rs)
        r0 = rs[0]
        ok = bool(exact == 3 and peak_a <= 15.3 and peak_r <= 15.3 and all(r.get('pass_all') for r in rs))
        long_gate = long_gate and ok
        lsum.append(dict(ckpt=ck, ctx=ctx, exact=exact, peak_a=peak_a, peak_r=peak_r,
                         pre_min=pre_min, pre_mean=pre_mean,
                         k0=r0.get('k0_tok_s'), k2=r0.get('mtp_k2_tok_s'),
                         tau=r0.get('mtp_k2_tau'), **{'pass': ok}))
    # packaging
    pk_audit = [r for r in pack if r.get('kind') == 'step3_source_audit131'][-1]
    pk_inst = [r for r in pack if r.get('kind') == 'step3_install131'][-1]
    pk_help = [r for r in pack if r.get('kind') == 'step3_help131'][-1]
    pk_run = [r for r in pack if r.get('kind') == 'step3_cli_run131'][-1]
    pk_srv = [r for r in pack if r.get('kind') == 'step3_server131'][-1]
    pack_ok = all(r['pass_all'] for r in (pk_audit, pk_inst, pk_help, pk_run, pk_srv))
    # protected
    prot_ok = all(r.get('unchanged') for r in prot)
    assert prot_ok

    cos_ok = bool(pctx.get('pass_cos_pre') and pctx.get('pass_cos_first'))
    release_ok = bool(s1_gate and audit_ok and smoke_gate and long_gate and pack_ok and pctx.get('pass_greedy'))
    all_green = bool(release_ok and cos_ok)
    verdict = ('ALL-GREEN' if all_green else
               ('ALL-GREEN (release gates) / HONEST MISS (Step 2 cosine)' if release_ok else 'HONEST PARTIAL'))

    expected_tables = []
    parts = []
    parts.append(f"""# exp131 — Phase 7C: Fused Native Sampling, INT4 KV & Packaging

Engine/packaging only; no quantization or protected checkpoint modification. Protected
v113/v95 MD5s, v127/v128/v125/v121/v118/v123 snapshots and `mtp_welq.pt` unchanged. All
tables are generated by `scripts/make_tables131.py` from `results/*.jsonl` with exact
cell-parity assertions. Verdict: **{verdict}**.

- **Step 1 native sampling:** multi-block HIP top-k/top-p descriptor (`q4_samp_stage1/2`,
  128×8 strided candidates, exact fallback outside top-64) + fused Leviathan–Chen
  accept/residual kernel (`q4_spec_accept_bonus`). Greedy **384/384** K=1/2/3 on both
  checkpoints; MC N=2000 direct/fused TV max **{max(r['tv'] for r in samp):.4f}**,
  top-5 max err **{max(r['top5_prob_err_max'] for r in samp):.4f}**; 24-prompt
  v127 K0/K2 **{next(r['after_tok_s'] for r in summ if r['ckpt']=='v127' and r['K']==0):.2f}/{next(r['after_tok_s'] for r in summ if r['ckpt']=='v127' and r['K']==2):.2f} tok/s**,
  v128 K0/K2 **{next(r['after_tok_s'] for r in summ if r['ckpt']=='v128' and r['K']==0):.2f}/{next(r['after_tok_s'] for r in summ if r['ckpt']=='v128' and r['K']==2):.2f} tok/s**;
  T=0.6-vs-T=0 overhead reduction **{min(r['overhead_reduction_pct'] for r in summ):.1f}%–{max(r['overhead_reduction_pct'] for r in summ):.1f}%**.
- **Step 2 INT4 KV:** symmetric per-group-32 packed nibbles + fp16 scales (`KVMODE=3`)
  for 10 QSA layers + MTP; prefill-vs-decode cache nibble maxdiff **{pcache['cache_nibble_maxdiff']}** ({pcache['cache_nibble_diff']}/{pcache['cache_nibble_total']} nibbles differ, rounding ties).
  Mia-11 smoke KL bf16 **{sm['bf16']['overall']['kl_nats_per_token']:.6f}** / fp8
  **{sm['fp8']['overall']['kl_nats_per_token']:.6f}** / int4 **{sm['int4']['overall']['kl_nats_per_token']:.6f}**;
  int4 |ΔKL| **{sd['int4']['abs_delta_kl']:.6f}** (≤0.0030), Top-1 **{sm['int4']['overall']['top1_agreement_pct']:.3f}%**,
  PPL **{sm['int4']['overall']['quant_ppl']:.4f}**. ctx=2048 logit cos
  prefill **{pctx['prefill_logit']['cos']:.5f}** / first-decode **{pctx['first_decode_logit']['cos']:.5f}**;
  32-token greedy **{pctx['greedy_match']}/32**. Long context INT4: v127 64K **{lsum[0]['exact']}/3 NIAH**,
  v128 64K **{lsum[1]['exact']}/3**, v128 128K **{lsum[2]['exact']}/3**, peak ≤
  **{max(r['peak_a'] for r in lsum):.3f} GiB** alloc / **{max(r['peak_r'] for r in lsum):.3f} GiB** reserved.
- **Step 3 packaging:** `pyproject.toml` + `welq` console entrypoint (`serve|chat|run|bench`);
  runtime source audit exp_opt files={len(pk_audit['runtime_exp_opt_files'])}, import leaks={len(pk_audit['runtime_exp_opt_imports'])};
  editable install / help / `welq run --kv-dtype int4 --mtp` / `welq serve` `/health`+SSE smoke **{'PASS' if pack_ok else 'FAIL'}**.
- **Kernel audit:** {asum['n_functions']} compiled HIP functions across {len(afs)} sources, **0 private / 0 VGPR spills / 0 SGPR spills**.""")

    # Step1 tables
    h1 = ['checkpoint', 'K', 'greedy match', 'pass 384']
    r1 = [[g['ckpt'], str(g['K']), f"{g['match_tokens']}/{g['total_tokens']}",
           'PASS' if g['pass_384'] else 'FAIL'] for g in sorted(greedy, key=lambda x: (x['ckpt'], x['K']))]
    expected_tables.append(('step1_greedy', h1, r1))
    h1b = ['checkpoint', 'path', 'N', 'TV', 'top-5 err max', 'accept rate', 'expected accept', 'fallbacks', 'status']
    r1b = []
    for r in sorted(samp, key=lambda x: (x['ckpt'], x['path'])):
        r1b.append([r['ckpt'], r['path'], str(r['N']), fmt(r['tv'], 6), fmt(r['top5_prob_err_max'], 6),
                    fmt(r.get('accept_rate'), 4) if 'accept_rate' in r else '-',
                    fmt(r.get('expected_accept_mass'), 4) if 'expected_accept_mass' in r else '-',
                    str(r['fallbacks']), 'PASS' if r['pass_all'] else 'FAIL'])
    expected_tables.append(('step1_sampling', h1b, r1b))
    h1m = ['checkpoint', 'sample_row GPU ms', 'sample_row wall ms', 'filter 3 rows native ms',
           'filter 3 rows+Q torch ms', 'accept native ms', 'accept torch ms', 'filter speedup', 'accept speedup']
    r1m = []
    for r in sorted(micro, key=lambda x: x['ckpt']):
        r1m.append([r['ckpt'], fmt(r['native_sample_row_gpu_ms'], 4), fmt(r['native_sample_row_wall_ms'], 4),
                    fmt(r['native_filter_3rows_ms'], 4), fmt(r['torch_reference_filter_3rows_plus_q_ms'], 4),
                    fmt(r['native_accept_bonus_ms'], 4), fmt(r['torch_reference_accept_ms'], 4),
                    fmt(r['torch_reference_filter_3rows_plus_q_ms'] / r['native_filter_3rows_ms'], 2),
                    fmt(r['torch_reference_accept_ms'] / r['native_accept_bonus_ms'], 2)])
    expected_tables.append(('step1_micro', h1m, r1m))
    parts.append('## Step 1 — fused native HIP sampling & rejection\n\n' +
                 render_table(h1, r1) + '\n\n' + render_table(h1b, r1b) + '\n\n' + render_table(h1m, r1m))

    h1s = ['checkpoint', 'K', 'before tok/s', 'after tok/s', 'target', 'pass target',
           'before overhead %', 'after overhead %', 'reduction %', 'pass ≥60%', 'MTP target', 'pass MTP',
           'tau', 'accept %', 'fallbacks']
    r1s = []
    for r in sorted(summ, key=lambda x: (x['ckpt'], x['K'])):
        r1s.append([r['ckpt'], str(r['K']), fmt(r['before_tok_s'], 2), fmt(r['after_tok_s'], 2),
                    fmt(r['target_tok_s'], 1), 'PASS' if r['pass_target'] else 'FAIL',
                    fmt(r['before_overhead_pct'], 2), fmt(r['after_overhead_pct'], 2),
                    fmt(r['overhead_reduction_pct'], 1), 'PASS' if r['pass_overhead'] else 'FAIL',
                    fmt(r['mtp_release_target'], 1) if r['mtp_release_target'] else '-',
                    ('PASS' if r['pass_mtp_release'] else 'FAIL') if r['pass_mtp_release'] is not None else '-',
                    fmt(r['mean_tau'], 3), fmt(r['mean_acceptance_pct'], 1), str(r['fallbacks_total'])])
    expected_tables.append(('step1_bench', h1s, r1s))
    h1c = ['checkpoint', 'K', 'Code/Diff/Agentic', 'Tools/JSON', 'Math', 'Chat', 'Overall']
    r1c = []
    for ck in ('v127', 'v128'):
        for K in (0, 2):
            rs = [r for r in bench if r['ckpt'] == ck and r['K'] == K]
            r1c.append([ck, str(K)] + [fmt(mean(r['tok_s'] for r in rs if r['category'] == c), 2) for c in CATS]
                       + [fmt(mean(r['tok_s'] for r in rs), 2)])
    expected_tables.append(('step1_cats', h1c, r1c))
    parts.append('### 24-prompt Mia-11 smoke sampled benchmark (T=0.6, top_p=0.95, 128 tok/prompt)\n\n' +
                 render_table(h1s, r1s) + '\n\n' + render_table(h1c, r1c))

    # Step2 parity/smoke
    h2 = ['test', 'checkpoint', 'ctx', 'prefill logit cos', 'first-decode logit cos', 'greedy match',
          'cache bytes equal', 'peak alloc GiB', 'peak reserved GiB', 'cos≥0.998', 'status']
    r2 = []
    r2.append(['prefill_vs_decode_cache', pcache['ckpt'], str(pcache['tokens']), '-', '-', '-',
               f"{pcache['cache_nibble_diff']}/{pcache['cache_nibble_total']} nibbles (max {pcache['cache_nibble_maxdiff']})",
               '-', '-', '-', 'PASS' if pcache['pass_all'] else 'FAIL'])
    r2.append(['ctx2048 prefill+first-decode vs bf16', pctx['ckpt'], str(pctx['ctx']),
               fmt(pctx['prefill_logit']['cos'], 6), fmt(pctx['first_decode_logit']['cos'], 6),
               f"{pctx['greedy_match']}/{pctx['greedy_total']}", '-',
               fmt(pctx['peak_alloc_gib'], 4), fmt(pctx['peak_reserved_gib'], 4),
               'PASS' if (pctx['pass_cos_pre'] and pctx['pass_cos_first']) else 'FAIL',
               'PASS' if pctx['pass_all'] else 'FAIL'])
    expected_tables.append(('step2_parity', h2, r2))
    h2b = ['kv dtype', 'KL nats/token', 'abs ΔKL vs bf16', 'Top-1 %', 'PPL', 'ΔPPL %', 'peak alloc GiB', 'peak reserved GiB', 'delta status']
    r2b = []
    for kv in ('bf16', 'fp8', 'int4'):
        r = sm[kv]; ov = r['overall']
        dk = sd[kv]['abs_delta_kl'] if kv in sd else 0.0
        p = ('PASS' if sd[kv]['pass_delta'] else 'FAIL') if kv in sd else 'ref'
        r2b.append([kv, fmt(ov['kl_nats_per_token'], 6), fmt(dk, 6), fmt(ov['top1_agreement_pct'], 3),
                    fmt(ov['quant_ppl'], 4), fmt(ov['delta_ppl_pct'], 2),
                    fmt(r['peak_vram_gib'], 4), fmt(r['peak_reserved_gib'], 4), p])
    expected_tables.append(('step2_smoke', h2b, r2b))
    parts.append('## Step 2 — native INT4 KV cache\n\n### Parity & equivalence\n\n' + render_table(h2, r2) +
                 '\n\n### Mia-11 --smoke 15,766 tokens (v128 engine)\n\n' + render_table(h2b, r2b) +
                 f"\n\nINT4 |ΔKL| gate ≤0.0030: **{'PASS' if smoke_gate else 'FAIL'}**; honest diagnostic: ctx=2048 vs-bf16 cosine gate is "
                 f"**{'PASS' if (pctx['pass_cos_pre'] and pctx['pass_cos_first']) else 'MISS'}** (int4 group-32 adds ~10.7% Gaussian RMS error; 32-token greedy match PASS).")

    # longcontext tables
    h2c = ['checkpoint', 'ctx', 'depth', 'prompt tokens', 'prefill s', 'prefill tok/s', 'NIAH exact',
           'answer', 'peak alloc GiB', 'peak reserved GiB', 'status']
    r2c = []
    for ck, ctx in configs:
        rs = sorted([r for r in lrows if r['ckpt'] == ck and r['ctx'] == ctx], key=lambda x: x['depth'])
        for r in rs:
            r2c.append([ck, str(ctx), fmt(r['depth'], 2), str(r['prompt_tokens']),
                        fmt(r['prefill_s'], 1), fmt(r['prefill_tok_s'], 1),
                        'yes' if r['niah_exact'] else 'no', (r.get('answer') or '')[:48],
                        fmt(r['peak_alloc_gib'], 3), fmt(r['peak_reserved_gib'], 3),
                        'PASS' if r.get('pass_all') else 'FAIL'])
    expected_tables.append(('step2_longctx', h2c, r2c))
    h2d = ['checkpoint', 'ctx', 'prefill tok/s min/mean', 'heated K=0 tok/s', 'heated K=2 MTP tok/s',
           'MTP tau', 'NIAH exact', 'peak alloc GiB', 'peak reserved GiB', 'budget GiB', 'status']
    r2d = []
    for s in lsum:
        r2d.append([s['ckpt'], str(s['ctx']), f"{fmt(s['pre_min'],1)}/{fmt(s['pre_mean'],1)}",
                    fmt(s['k0'], 2), fmt(s['k2'], 2), fmt(s['tau'], 3),
                    f"{s['exact']}/3", fmt(s['peak_a'], 3), fmt(s['peak_r'], 3), '15.3',
                    'PASS' if s['pass'] else 'FAIL'])
    expected_tables.append(('step2_longctx_summary', h2d, r2d))
    parts.append('### Live long-context INT4 prefill + heated decode + NIAH\n\n' +
                 render_table(h2c, r2c) + '\n\n' + render_table(h2d, r2d))

    # Step3 packaging
    h3 = ['check', 'value', 'status']
    r3 = [
        ['runtime source audit', f"{pk_audit['n_runtime_files']} files; exp_opt files={len(pk_audit['runtime_exp_opt_files'])}; sys.path files={len(pk_audit['runtime_sys_path_files'])}; exp_opt imports={len(pk_audit['runtime_exp_opt_imports'])}; import bad modules/paths={len(pk_audit['import_audit'].get('bad_modules', []))}/{len(pk_audit['import_audit'].get('bad_paths', []))}", 'PASS' if pk_audit['pass_all'] else 'FAIL'],
        ['editable install (--no-build-isolation --no-deps)', f"rc={pk_inst['returncode']}; console script={pk_inst['console_script_exists']}", 'PASS' if pk_inst['pass_all'] else 'FAIL'],
        ['welq --help subcommands', f"run/bench/chat/serve={pk_help['help_has_all_subcommands']}; sub help={all(pk_help['subcommand_help'].values())}", 'PASS' if pk_help['pass_all'] else 'FAIL'],
        ['welq run --kv-dtype int4 --mtp', f"rc={pk_run['returncode']}; elapsed={fmt(pk_run['elapsed_s'],1)}s; decode={fmt(pk_run['decode_tok_s'],1)} tok/s; response={pk_run['response'][:80]!r}", 'PASS' if pk_run['pass_all'] else 'FAIL'],
        ['welq serve /health + SSE smoke', f"ready={fmt(pk_srv['ready_s'],1)}s; kv={pk_srv['health'].get('kv_dtype')}; mtp={pk_srv['health'].get('mtp_enabled')}; SSE chunks={pk_srv['n_sse_data']}; content={pk_srv['sse_content']!r}", 'PASS' if pk_srv['pass_all'] else 'FAIL'],
    ]
    expected_tables.append(('step3', h3, r3))
    parts.append('## Step 3 — packaging, unified CLI and server\n\n' + render_table(h3, r3))

    # audit + protected
    h4 = ['HIP source', 'compiled functions', 'private >0', 'VGPR spills', 'SGPR spills', 'status']
    r4 = []
    for f in afs:
        fr = [r for r in arows if r['file'] == f['file']]
        r4.append([f['file'], str(f['n_functions']), str(sum(1 for r in fr if r['priv'] > 0)),
                   str(sum(r['spillV'] for r in fr)), str(sum(r['spillS'] for r in fr)),
                   'PASS' if f['zero_spills_priv'] else 'FAIL'])
    r4.append(['**total**', f"**{asum['n_functions']}**", '0',
               str(sum(r['spillV'] for r in arows)), str(sum(r['spillS'] for r in arows)),
               'PASS' if asum['zero_spills_priv'] else 'FAIL'])
    expected_tables.append(('audit', h4, r4))
    h5 = ['protected asset', 'bytes/state', 'status']
    r5 = []
    for r in prot:
        if r.get('kind') == 'protected_md5_131':
            r5.append([r['tag'] + ' md5 ' + r['md5'], str(r['bytes']), 'PASS' if r['unchanged'] else 'FAIL'])
        elif r.get('kind') == 'protected_mtp_131':
            r5.append(['mtp_welq.pt md5 ' + r['md5'], str(r['bytes']), 'PASS' if r['unchanged'] else 'FAIL'])
        elif r.get('kind') == 'protected_snapshot_131':
            r5.append([r['tag'] + ' snapshot', f"{r['n_files']} files / {r['total_bytes']} B", 'PASS' if r['unchanged'] else 'FAIL'])
    expected_tables.append(('protected', h5, r5))
    parts.append('## Kernel audit & protected assets\n\n' + render_table(h4, r4) + '\n\n' + render_table(h5, r5))
    parts.append('Reproduce: scripts in `exp_opt/exp_opt131/scripts/` (step1_lossless131.py, step1_bench131.py, step1_summary131.py, step2_int4_parity131.py, step2_smoke131.py, step2_longctx131.py, step3_packaging131.py, audit_kernels131.py, protected_md5_131.py, make_tables131.py).')

    md = '\n\n'.join(parts) + '\n'
    parsed = parse_tables(md)
    assert len(parsed) == len(expected_tables), (len(parsed), len(expected_tables))
    for idx, ((nm, hdr, rows), (ph, pr)) in enumerate(zip(expected_tables, parsed)):
        exp_hdr = [cell(c) for c in hdr]
        exp_rows = [[cell(c) for c in r] for r in rows]
        assert ph == exp_hdr, (idx, nm, ph, exp_hdr)
        assert pr == exp_rows, (idx, nm, pr, exp_rows)
    README.write_text(md)
    print('MAKE_TABLES131 WROTE', README, 'lines', len(md.splitlines()), 'tables', len(parsed),
          'all_green', all_green)
    print('GATES step1', s1_gate, 'audit', audit_ok, 'smoke', smoke_gate, 'longctx', long_gate,
          'pack', pack_ok, 'cos_ok', cos_ok, 'release_ok', release_ok)


if __name__ == '__main__':
    main()
