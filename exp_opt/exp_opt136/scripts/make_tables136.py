"""Generate exp_opt/exp_opt136/README.md tables programmatically from results/*.jsonl
with exact cell-parity assertions, and update root README.md concisely (<=160 lines)."""
from __future__ import annotations
import json, re
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt136/results'
README = ROOT / 'exp_opt/exp_opt136/README.md'
ROOT_README = ROOT / 'README.md'


def load(name):
    p = RES / name
    rows = [json.loads(l) for l in open(p) if l.strip()]
    assert rows, p
    return rows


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


def f(x, n=2):
    if x is None or x == '-':
        return '-'
    return f'{float(x):.{n}f}'


def main():
    parity = load('step1_parity136.jsonl')
    prof = load('step1_profile136.jsonl')
    audit = load('step2_kernel_audit136.jsonl')
    bench = load('step2_bench136.jsonl')
    mm = load('step2_mm136.jsonl')
    prefix = load('step2_prefix136.jsonl')
    decode = load('step3_decode136.jsonl')
    server = load('step3_server136.jsonl')
    pytest = load('step3_pytest136.jsonl')
    src = load('step3_source_audit136.jsonl')
    prot = load('protected_md5_136.jsonl')

    # ---- parity assertions ----
    prow = [r for r in parity if r.get('kind') == 'parity136']
    eqrow = [r for r in parity if r.get('kind') == 'chunk_equiv136']
    psum = next(r for r in parity if r.get('kind') == 'parity_global_summary136')
    assert psum['pass_all'] and len(prow) == 8 and len(eqrow) == 4
    for r in prow:
        assert r['pass_all'] and r['pass_parity'] and r['greedy_exact']
        assert r['greedy_match'] == 32 and r['cos_sim'] >= 0.9999 and r['rel_L2'] <= 0.005
    for r in eqrow:
        assert r['pass_all'] and r['bit_equal'] and r['max_abs'] == 0.0 and r['greedy_match'] == 32
    # ---- profile assertions ----
    pr = {(r['phase'], r['ctx']): r for r in prof if r.get('kind') == 'profile136'}
    assert set(pr) == {('before', 2048), ('before', 8192), ('after', 2048), ('after', 8192)}
    for ctx in (2048, 8192):
        assert pr[('after', ctx)]['unprofiled_wall_ms'] < pr[('before', ctx)]['unprofiled_wall_ms']
        assert pr[('before', ctx)]['chunk_size'] == pr[('after', ctx)]['chunk_size'] == 512
    # ---- audit ----
    a_entries = [r for r in audit if r.get('kind') == 'resource136']
    a_files = [r for r in audit if r.get('kind') == 'resource_file_summary136']
    a_sum = next(r for r in audit if r.get('kind') == 'resource_global_summary136')
    assert a_sum['zero_spills_priv'] and len(a_entries) == a_sum['n_functions'] >= 700
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in a_entries)
    assert len(a_files) == 2 and all(r['zero_spills_priv'] and r['compile_rc'] == 0 for r in a_files)
    # ---- bench assertions ----
    b = [r for r in bench if r.get('kind') == 'bench136']
    assert len(b) == 7 and all(r['pass_all'] for r in b)
    bf = {(r['ckpt'], r['ctx']): r for r in b if r['phase'] == 'heated_bf16'}
    assert set(bf) == {('v127', 2048), ('v127', 8192), ('v128', 2048), ('v128', 8192)}
    for (ck, ctx), r in bf.items():
        assert r['pass_speed'] and r['pass_vram'] and r['tok_s'] >= (2300.0 if ctx == 2048 else 2400.0)
        if ck == 'v127' and ctx == 8192:
            assert r['peak_reserved_gib'] <= 14.5
    l32 = [r for r in b if r['phase'] == 'long_32k_int4']
    assert len(l32) == 2 and all(r['pass_vram'] and r['peak_reserved_gib'] <= 15.0 for r in l32)
    niah = next(r for r in b if r['phase'] == 'niah_128k_int4')
    assert niah['pass_all'] and niah['pass_niah'] and niah['peak_reserved_gib'] <= 15.0
    # ---- mm / prefix ----
    mm_rows = [r for r in mm if r.get('kind') == 'mm136']
    mm_sum = [r for r in mm if r.get('kind') == 'mm_summary136']
    assert len(mm_rows) == 6 and len(mm_sum) == 2
    for r in mm_sum:
        assert r['pass_all'] and r['qa_pass'] == 3 and r['n_images'] == 3
    assert all(r['pass_all'] for r in mm_rows)
    assert len(prefix) == 2 and all(r['pass_all'] and r['greedy_match'] == 32 and r['cos'] >= 0.999999 for r in prefix)
    # ---- decode / b4 / short / server ----
    dec = {r['ckpt']: r for r in decode if r.get('kind') == 'decode136'}
    assert set(dec) == {'v127', 'v128'}
    assert dec['v127']['pass_all'] and dec['v127']['emit_tok_s'] >= 167.0
    assert dec['v128']['pass_all'] and dec['v128']['emit_tok_s'] >= 172.0
    b4 = [r for r in decode if r.get('kind') == 'b4reg136']
    assert len(b4) == 2 and all(r['pass_all'] and r['aggregate_tok_s'] >= 318.0 and r['regression_pct'] >= -1.0 for r in b4)
    sp = [r for r in decode if r.get('kind') == 'shortpath136']
    assert len(sp) == 4 and all(r['pass_all'] and r['native_path'] and r['max_abs_vs_seq'] == 0.0 for r in sp)
    assert all(r['wall_ms'] <= 185.0 for r in sp if r['prompt_tokens'] <= 22)
    sv = server[0]
    assert sv['pass_all'] and sv['pass_sse'] and sv['pass_short_ttft']
    assert sv['short_prompt_tokens'] == 22 and sv['short_ttft_ms'] <= 190.0
    assert sv['request']['status'] == 200 and sv['request']['done'] and sv['request']['nt'] > 0
    # ---- pytest / source / protected ----
    py_sum = next(r for r in pytest if r.get('kind') == 'pytest_summary136')
    py_fast = next(r for r in pytest if r.get('kind') == 'pytest_fast136')
    py_gpu = next(r for r in pytest if r.get('kind') == 'pytest_gpu136')
    assert py_sum['pass_all'] and py_sum['fast_failed'] == 0 and py_sum['gpu_failed'] == 0
    assert py_sum['fast_passed'] >= 28 and py_sum['gpu_passed'] >= 4 and py_sum['fast_duration_s'] < 30.0
    assert py_fast['skipped'] == py_gpu['passed'] == py_sum['gpu_passed']
    sa = src[0]
    assert sa['pass_all'] and sa['zero_forbidden'] and sa['pure_bf16_prefill'] and sa['disk_free_unchanged']
    assert all(r.get('unchanged') for r in prot)
    md5s = {r['tag']: r['md5'] for r in prot if r.get('kind') == 'protected_md5_136'}
    assert md5s['v113'] == '92dadb945c5f714ed405a3332179406d'
    assert md5s['v95'] == 'd61571d4b6bd044944ffb57624b7d65d'
    assert next(r for r in prot if r.get('kind') == 'protected_mtp_136')['md5'] == '3daf20e4f3618781fcfceda39dbce2e9'
    assert next(r for r in prot if r.get('kind') == 'protected_vision_136')['md5'] == '23db3f26649d4aed0485fa40c8f5e43e'
    assert len([r for r in prot if r.get('kind') == 'protected_snapshot_136']) == 6

    # ---- tables ----
    t1_rows = []
    for phase in ('before', 'after'):
        for ctx in (2048, 8192):
            r = pr[(phase, ctx)]
            t1_rows.append(['v127', phase, ctx, f(r['dense_ms']), f(r['moe_dequant_ms']),
                            f(r['moe_gemm_ms']), f(r['gdn_ms']), f(r['qsa_ms']),
                            f(r['overhead_ms']), f(r['wall_ms']), f(r['unprofiled_wall_ms']),
                            f(r['unprofiled_tok_s'], 1)])
    t1 = render_table(['ckpt', 'phase', 'ctx', 'Dense ms', 'MoE Dequant ms', 'MoE GEMM ms',
                       'GDN ms', 'QSA ms', 'Overhead ms', 'profile wall ms', 'unprofiled wall ms',
                       'unprofiled tok/s'], t1_rows)

    t2_rows = []
    for ck in ('v127', 'v128'):
        for ctx in (128, 2048):
            for ch in (256, 512):
                r = next(x for x in prow if x['ckpt'] == ck and x['ctx'] == ctx and x['chunk_size'] == ch)
                t2_rows.append([ck, ctx, ch, f(r['cos_sim'], 8), f(r['rel_L2'], 8),
                                f"{r['greedy_match']}/{r['greedy_total']}",
                                'PASS' if r['pass_all'] else 'FAIL'])
    t2 = render_table(['ckpt', 'ctx', 'chunk', 'cos sim', 'rel L2', 'greedy next-token', 'status'], t2_rows)

    t3_rows = []
    for ck in ('v127', 'v128'):
        for ctx in (128, 2048):
            r = next(x for x in eqrow if x['ckpt'] == ck and x['ctx'] == ctx)
            t3_rows.append([ck, ctx, f"{r['chunk_a']} vs {r['chunk_b']}", f(r['max_abs'], 6),
                            f"{r['greedy_match']}/{r['greedy_total']}",
                            'YES' if r['bit_equal'] else 'NO', 'PASS' if r['pass_all'] else 'FAIL'])
    t3 = render_table(['ckpt', 'ctx', 'chunk equivalence', 'max abs', 'greedy next-token', 'bit equal', 'status'], t3_rows)

    t4_rows = []
    for r in sorted(b, key=lambda x: ({'heated_bf16': 0, 'long_32k_int4': 1, 'niah_128k_int4': 2}[x['phase']], x['ckpt'], x['ctx'])):
        seg = r.get('seg', '-')
        target = f(r['target_tok_s'], 1) if 'target_tok_s' in r else '-'
        extra = 'NIAH ' + ('exact' if r.get('niah_exact') else 'miss') if r['phase'] == 'niah_128k_int4' else '-'
        t4_rows.append([r['ckpt'], r['ctx'], r['kv_dtype'], f"{r['chunk_size']}/{seg}",
                        f(r['tok_s'], 1), target, f(r['peak_reserved_gib'], 4),
                        f(r['peak_limit_gib'], 1), extra, 'PASS' if r['pass_all'] else 'FAIL'])
    t4 = render_table(['ckpt', 'ctx', 'KV', 'chunk/seg', 'tok/s', 'target tok/s', 'peak reserved GiB',
                       'VRAM limit GiB', 'NIAH', 'status'], t4_rows)

    t5_rows = []
    for r in a_files:
        t5_rows.append([r['file'], r['n_functions'], 0 if r['zero_spills_priv'] else '>0',
                        '0', r['source_sha256'][:12], 'PASS' if r['zero_spills_priv'] else 'FAIL'])
    t5_rows.append(['**total**', a_sum['n_functions'], 0, 0, '-', 'PASS' if a_sum['zero_spills_priv'] else 'FAIL'])
    t5 = render_table(['HIP source', 'compiled functions', 'private >0', 'VGPR/SGPR spills',
                       'source sha256 (12)', 'status'], t5_rows)

    r6 = []
    for ck in ('v127', 'v128'):
        d = dec[ck]
        r6.append([f'decode T=0.6 hybrid {ck}', f"{f(d['emit_tok_s'])} emitted tok/s ({f(d['requested_tok_s'])} requested), acc {f(d['acceptance_pct'],2)}%, tau {f(d['tau'],3)}",
                   f">={f(d['target_tok_s'],1)} tok/s", 'PASS' if d['pass_all'] else 'FAIL'])
    b4v = {r['ckpt']: r for r in b4}
    for ck in ('v127', 'v128'):
        r = b4v[ck]
        r6.append([f'B=4 ctx128 replicated {ck}', f"{f(r['aggregate_tok_s'],1)} tok/s ({f(r['regression_pct'],2)}% vs exp134 {f(r['baseline134_tok_s'],1)})",
                   '>=318 tok/s, >=-1%', 'PASS' if r['pass_all'] else 'FAIL'])
    for ck in ('v127', 'v128'):
        r22 = next(x for x in sp if x['ckpt'] == ck and x['prompt_tokens'] == 22)
        r48 = next(x for x in sp if x['ckpt'] == ck and x['prompt_tokens'] == 48)
        r6.append([f'short T=22 native path {ck}', f"{f(r22['wall_ms'],1)} ms, max_abs {r22['max_abs_vs_seq']}",
                   '<=185 ms, bit-identical', 'PASS' if r22['pass_all'] else 'FAIL'])
        r6.append([f'short T=48 native path {ck}', f"{f(r48['wall_ms'],1)} ms, max_abs {r48['max_abs_vs_seq']}",
                   'native path bit-identical', 'PASS' if r48['pass_all'] else 'FAIL'])
    r6.append(['welq serve 22-token SSE TTFT', f"{f(sv['short_ttft_ms'],2)} ms (prompt {sv['short_prompt_tokens']} tok); live SSE {sv['request']['nt']} toks status {sv['request']['status']}",
               '<=190 ms & SSE PASS', 'PASS' if sv['pass_all'] else 'FAIL'])
    for r in mm_sum:
        r6.append([f'multimodal QA {r["ckpt"]}', f"{r['qa_pass']}/{r['n_images']} images, peak {f(r['peak_reserved_gib'],3)} GiB",
                   '3/3 QA', 'PASS' if r['pass_all'] else 'FAIL'])
    for r in prefix:
        r6.append([f'PrefixStateCache 8K->+128 {r["ckpt"]}', f"{r['greedy_match']}/{r['greedy_total']} greedy, cos {f(r['cos'],8)}, rel {f(r['rel_l2'],8)}",
                   '32/32 exact', 'PASS' if r['pass_all'] else 'FAIL'])
    r6.append(['pytest fast + GPU', f"{py_sum['fast_passed']} fast + {py_sum['gpu_passed']} GPU passed, {py_sum['total_failed']} failed ({f(py_sum['fast_duration_s'],2)}s fast)",
               '100% pass, fast <30s', 'PASS' if py_sum['pass_all'] else 'FAIL'])
    r6.append(['source audit / disk', f"{sa['n_files']} files, {sa['forbidden_imports_or_syspath']} forbidden, pure_bf16={sa['pure_bf16_prefill']}, free {f(sa['disk_free_gib'],3)} GiB",
               '0 forbidden imports / pure-BF16', 'PASS' if sa['pass_all'] else 'FAIL'])
    t6 = render_table(['gate', 'result', 'threshold', 'status'], r6)

    t7_rows = []
    for r in prot:
        if r.get('kind') == 'protected_snapshot_136':
            t7_rows.append([r['tag'], f"{r['n_files']} files / {r['total_bytes']} B", 'byte/mtime snapshot', 'PASS' if r['unchanged'] else 'FAIL'])
        else:
            t7_rows.append([r['tag'], f"{r['bytes']} B md5 {r['md5']}", 'unchanged', 'PASS' if r['unchanged'] else 'FAIL'])
    t7 = render_table(['protected asset', 'bytes/state', 'gate', 'status'], t7_rows)

    lines = [
        '# exp136 — Phase 8E: Pure-BF16 Chunked Prefill Acceleration',
        '',
        'Prefill-only pure-BF16 path on `welq/engine/qwen4_prefill.py` + `welq/kernels/gemv_col256.hip`',
        '(no checkpoint/quantization edits; protected assets unchanged). Every dense/MoE/attention',
        'GEMM uses BF16 hi+lo pair dequantization and FP32-accumulated BF16 GEMMs; no FP16 activation',
        'downcasts. All tables below are generated from `exp_opt/exp_opt136/results/*.jsonl` by',
        '`scripts/make_tables136.py` with exact cell-parity assertions. **Gates: ALL-GREEN PASS.**',
        '',
        '## Summary',
        f"- **Step 1 parity:** strict prefill-vs-decode parity PASS on v127 & v128 at T=128 and T=2,048",
        f"  for chunk=256 and locked chunk=512 (cos >= 0.9999, rel L2 <= 0.005, 32/32 greedy); chunk256 vs",
        '  chunk512 bit-equal on all four cases.',
        f"- **Step 1 profile (v127, chunk=512):** unprofiled 2K wall **{f(pr[('before',2048)]['unprofiled_wall_ms'],1)} -> {f(pr[('after',2048)]['unprofiled_wall_ms'],1)} ms**",
        f"  ({f(pr[('before',2048)]['unprofiled_tok_s'],1)} -> {f(pr[('after',2048)]['unprofiled_tok_s'],1)} tok/s); 8K wall",
        f"  **{f(pr[('before',8192)]['unprofiled_wall_ms'],1)} -> {f(pr[('after',8192)]['unprofiled_wall_ms'],1)} ms**",
        f"  ({f(pr[('before',8192)]['unprofiled_tok_s'],1)} -> {f(pr[('after',8192)]['unprofiled_tok_s'],1)} tok/s).",
        f"- **Step 2 heated prefill:** v127 **{f(bf[('v127',2048)]['tok_s'],1)} / {f(bf[('v127',8192)]['tok_s'],1)} tok/s** at 2K/8K",
        f"  (>=2300 / >=2400), v128 **{f(bf[('v128',2048)]['tok_s'],1)} / {f(bf[('v128',8192)]['tok_s'],1)} tok/s**;",
        f"  v127 peak reserved **{f(bf[('v127',8192)]['peak_reserved_gib'],4)} GiB** @8K (<=14.5); 32K int4 v127/v128",
        f"  **{f(l32[0]['peak_reserved_gib'],4)} / {f(l32[1]['peak_reserved_gib'],4)} GiB** (<=15.0); v127 128K int4 NIAH exact,",
        f"  peak reserved **{f(niah['peak_reserved_gib'],4)} GiB** (<=15.0).",
        f"- **Regression / audit:** exp135 T0.6 hybrid **{f(dec['v127']['emit_tok_s'],2)} / {f(dec['v128']['emit_tok_s'],2)} emitted tok/s**",
        f"  (>=167/172); B=4 ctx128 **{f(b4v['v127']['aggregate_tok_s'],1)} / {f(b4v['v128']['aggregate_tok_s'],1)} tok/s**",
        f"  (>=318, regression {f(b4v['v127']['regression_pct'],2)}% / {f(b4v['v128']['regression_pct'],2)}%);",
        f"  22-token native path **{f(next(x for x in sp if x['ckpt']=='v127' and x['prompt_tokens']==22)['wall_ms'],1)} ms** (<=185);",
        f"  22-token live SSE TTFT **{f(sv['short_ttft_ms'],1)} ms** (<=190); multimodal QA 3/3 both ckpts; PrefixStateCache",
        f"  8K->+128 32/32 both ckpts; HIP audit **{a_sum['n_functions']} functions, 0 private / 0 spills**;",
        f"  pytest **{py_sum['total_passed']} passed, 0 failed** ({py_sum['fast_passed']} fast + {py_sum['gpu_passed']} GPU);",
        f"  0 forbidden runtime imports; pure-BF16 source audit PASS; disk free {f(sa['disk_free_gib'],3)} GiB.",
        '',
        '## Implementation highlights',
        '- `qwen4_prefill.py`: pure-BF16 hi+lo pair dequant + 3-term/stacked BF16 GEMMs with FP32 accumulation;',
        '  transposed dense layout for large outputs; MoE low-count expert direct packed-weight decode pairs;',
        '  fused GDN conv/prep/triangular solve/state loop/post; paired-head QSA bf16 KV mode; fused HC',
        '  RMSNorm + inject-add and chunk-local MLP HC fusion; cached static MoE metadata and single-sort',
        '  active/low assignment partitioning; 22-token short-prompt native decode fast path retained.',
        '- `gemv_col256.hip`: batched BF16 pair dequant, block MoE GEMM/epilogues, low-count pair GEMV/scatter,',
        '  GDN/QSA fused kernels and HC/attention fusion kernels; audit compiled with',
        '  `-Rpass-analysis=kernel-resource-usage` (0 spills/private across all functions).',
        '- Parity-locked hybrid HC: exact FP32 down projection (260 rows) + BF16 pair up projection.',
        '- Memory control for long contexts: smaller slab cap/padded rows + segmented 1K-token resume',
        '  prefill keeps v127 within 15.0 GiB at 32K/128K; scripts set `PYTORCH_CUDA_ALLOC_CONF=""` before',
        '  engine import and no expandable_segments.',
        '',
        '## Step 1 — v127 before/after prefill component profile (ms, chunk=512)',
        '',
        t1,
        '',
        '## Step 1 — strict prefill-vs-decode parity (fp32 KV)',
        '',
        t2,
        '',
        '### chunk=256 vs chunk=512 equivalence',
        '',
        t3,
        '',
        '## Step 2–3 — heated prefill speed, parity, VRAM and NIAH',
        '',
        t4,
        '',
        '## HIP kernel resource audit (`-Rpass-analysis=kernel-resource-usage`)',
        '',
        t5,
        '',
        '## Regression, serving, multimodal, prefix-cache, pytest and source gates',
        '',
        t6,
        '',
        '## Protected assets (unchanged)',
        '',
        t7,
        '',
        'Reproduce: scripts in `exp_opt/exp_opt136/scripts/` (`step1_parity136.py`, `step1_profile136.py`,',
        '`step2_bench136.py`, `step2_mm136.py`, `step2_prefix136.py`, `step2_kernel_audit136.py`,',
        '`step3_decode136.py`, `step3_server136.py`, `step3_pytest136.py`, `step3_source_audit136.py`,',
        '`protected_md5_136.py`, `make_tables136.py`).',
    ]
    content = '\n'.join(lines) + '\n'
    expected = [(['ckpt', 'phase', 'ctx', 'Dense ms', 'MoE Dequant ms', 'MoE GEMM ms',
                  'GDN ms', 'QSA ms', 'Overhead ms', 'profile wall ms', 'unprofiled wall ms',
                  'unprofiled tok/s'], t1_rows),
                (['ckpt', 'ctx', 'chunk', 'cos sim', 'rel L2', 'greedy next-token', 'status'], t2_rows),
                (['ckpt', 'ctx', 'chunk equivalence', 'max abs', 'greedy next-token', 'bit equal', 'status'], t3_rows),
                (['ckpt', 'ctx', 'KV', 'chunk/seg', 'tok/s', 'target tok/s', 'peak reserved GiB',
                  'VRAM limit GiB', 'NIAH', 'status'], t4_rows),
                (['HIP source', 'compiled functions', 'private >0', 'VGPR/SGPR spills',
                  'source sha256 (12)', 'status'], t5_rows),
                (['gate', 'result', 'threshold', 'status'], r6),
                (['protected asset', 'bytes/state', 'gate', 'status'], t7_rows)]
    got = parse_tables(content)
    assert len(got) == len(expected), (len(got), len(expected))
    for (h0, r0), (h1, r1) in zip(expected, got):
        assert h0 == h1 and [[cell(c) for c in r] for r in r0] == r1, (h0, h1, r0[:1], r1[:1])
    README.write_text(content)
    print('wrote', README, 'lines', len(content.splitlines()), flush=True)

    # ---- concise root README update (<=160 lines) ----
    root = ROOT_README.read_text()
    old_intro = ('Across **135 experiments**, all under\n'
                 '`exp_opt/` (`exp_opt/exp_opt1` … `exp_opt/exp_opt135`).')
    new_intro = ('Across **136 experiments**, all under\n'
                 '`exp_opt/` (`exp_opt/exp_opt1` … `exp_opt/exp_opt136`).')
    if new_intro not in root:
        assert old_intro in root
        root = root.replace(old_intro, new_intro)
    start = root.index('## Latest result —')
    end = root.index('### Prior quality record')
    latest = (
        '## Latest result — Phase 8E (exp136, pure-BF16 chunked prefill acceleration)\n\n'
        'Prefill-only pure-BF16 path (`qwen4_prefill.py` + `gemv_col256.hip`); no quantization/checkpoint edits;\n'
        'protected v113/v95 MD5s, six snapshots, `mtp_welq.pt` and `vision_welq.pt` unchanged.\n'
        'Tables generated from `exp_opt/exp_opt136/results/*.jsonl` with exact cell-parity assertions.\n\n'
        f"- **Parity:** strict v127/v128 T=128 & T=2,048 prefill-vs-decode PASS for chunk=256/512\n"
        f"  (cos>=0.9999, rel L2<=0.005, 32/32 greedy; chunk256==512 bit-equal).\n"
        f"- **Speed/VRAM:** v127 **{f(bf[('v127',2048)]['tok_s'],1)} / {f(bf[('v127',8192)]['tok_s'],1)} tok/s** @2K/8K,\n"
        f"  v128 **{f(bf[('v128',2048)]['tok_s'],1)} / {f(bf[('v128',8192)]['tok_s'],1)} tok/s** (>=2300/>=2400);\n"
        f"  v127 8K peak **{f(bf[('v127',8192)]['peak_reserved_gib'],4)} GiB** (<=14.5); 32K int4 **{f(l32[0]['peak_reserved_gib'],3)}/{f(l32[1]['peak_reserved_gib'],3)} GiB**;\n"
        f"  128K int4 NIAH exact peak **{f(niah['peak_reserved_gib'],4)} GiB** (<=15.0).\n"
        f"- **Regression/audit:** exp135 T0.6 hybrid **{f(dec['v127']['emit_tok_s'],2)} / {f(dec['v128']['emit_tok_s'],2)} emitted tok/s**,\n"
        f"  B=4 **{f(b4v['v127']['aggregate_tok_s'],1)} / {f(b4v['v128']['aggregate_tok_s'],1)} tok/s**, 22-token native\n"
        f"  **{f(next(x for x in sp if x['ckpt']=='v127' and x['prompt_tokens']==22)['wall_ms'],1)} ms**; multimodal QA 3/3, prefix-cache 32/32,\n"
        f"  **{a_sum['n_functions']} HIP funcs 0 spills/priv**, pytest **{py_sum['total_passed']} pass, 0 fail**.\n\n"
        'Prior Phase 8D release (exp135) remains in `exp_opt/exp_opt135/README.md`.\n\n'
    )
    root = root[:start] + latest + root[end:]
    root = root.replace('`exp_opt/exp_opt1` … `exp_opt/exp_opt135/` — all experiments',
                        '`exp_opt/exp_opt1` … `exp_opt/exp_opt136/` — all experiments')
    marker = '| Phase 8D | exp135 | Decode/MTP only: confidence-gated K=1..5 M=2..6 MTP + suffix hybrid, lossless 384/384 & code 256/256, hybrid 168.4/169.0/176.2/174.5 tok/s, code 211-240, 32K fp8 15.09 GiB, B=4 318.5/321.4, 630 HIP 0 spills, pytest 28 pass. | `exp_opt/exp_opt135/README.md` |\n'
    row = (f"| Phase 8E | exp136 | Pure-BF16 chunked prefill: strict parity v127/v128 T128/T2048 chunk256/512, "
           f"2K/8K **{f(bf[('v127',2048)]['tok_s'],1)}/{f(bf[('v127',8192)]['tok_s'],1)}** and "
           f"**{f(bf[('v128',2048)]['tok_s'],1)}/{f(bf[('v128',8192)]['tok_s'],1)}** tok/s, 8K peak "
           f"{f(bf[('v127',8192)]['peak_reserved_gib'],3)} GiB, 128K NIAH exact, {a_sum['n_functions']} HIP 0 spills, "
           f"pytest {py_sum['total_passed']} pass. | `exp_opt/exp_opt136/README.md` |\n")
    assert marker in root
    if '| Phase 8E | exp136 |' not in root:
        root = root.replace(marker, marker + row)
    if '- Latest results: exp136 Phase 8E' in root:
        old_status_start = root.index('- Latest results: exp136 Phase 8E')
    else:
        old_status_start = root.index('- Latest results: exp135 Phase 8D')
    old_status_end = root.index('- Mia v3-12GB', old_status_start)
    new_status = (
        '- Latest results: exp136 Phase 8E **ALL-GREEN**: pure-BF16 prefill strict parity both ckpts\n'
        '  T128/T2048, 2K/8K speed targets with v127 8K peak <=14.5 GiB, 32K/128K VRAM <=15.0 GiB,\n'
        '  NIAH exact, multimodal/prefix-cache/decode/B4/server regression PASS, HIP 0 spills, pytest\n'
        '  32 pass, protected assets unchanged. Prior exp135, exp134, exp128 and exp129-133 release\n'
        '  gates remain as documented (exp131 honest INT4-cos miss; exp133 disk-headroom note).\n')
    root = root[:old_status_start] + new_status + root[old_status_end:]
    ROOT_README.write_text(root)
    nlines = len(root.splitlines())
    assert nlines <= 160, nlines
    print('updated root README lines', nlines, flush=True)


if __name__ == '__main__':
    main()
