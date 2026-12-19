"""Generate exp_opt134/README.md tables programmatically from results/*.jsonl with exact
cell-parity assertions, and update root README.md concisely (<=160 lines)."""
from __future__ import annotations
import json, re, sys
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt134/results'
README = ROOT / 'exp_opt/exp_opt134/README.md'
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
    if x is None:
        return '-'
    return f'{float(x):.{n}f}'


def main():
    parity = load('step1_parity134.jsonl')
    reg = load('step1_reg134.jsonl')
    bench = load('step2_bench134.jsonl')
    audit = load('step2_kernel_audit134.jsonl')
    server = load('step3_server134.jsonl')
    pytest = load('step3_pytest134.jsonl')
    src = load('step3_source_audit134.jsonl')
    prot = load('protected_md5_134.jsonl')

    p_rows = [r for r in parity if r.get('kind') == 'parity134']
    p_sum = {r['ckpt']: r for r in parity if r.get('kind') == 'parity_summary134'}
    assert len(p_rows) == 6 and set(p_sum) == {'v127', 'v128'}
    for ck in ('v127', 'v128'):
        s = p_sum[ck]
        assert s['b4_matched'] == 256 and s['b4_total'] == 256
        assert s['b2_matched'] == 256 and s['b2_total'] == 256
        assert s['step0_cos'] >= 0.99999 and s['pass_all']
        b4 = next(r for r in p_rows if r['ckpt'] == ck and r['B'] == 4)
        assert b4['exact'] and b4['per_slot_matched'] == [64, 64, 64, 64]
        assert len(set(b4['prompt_lens'])) == 4, b4['prompt_lens']

    a_entries = [r for r in audit if r.get('kind') == 'resource134']
    a_files = [r for r in audit if r.get('kind') == 'resource_file_summary134']
    a_sum = next(r for r in audit if r.get('kind') == 'resource_global_summary134')
    assert len(a_entries) == a_sum['n_functions'] >= 565
    assert a_sum['zero_spills_priv'] and all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in a_entries)
    assert all(r['zero_spills_priv'] for r in a_files)

    reg_rows = [r for r in reg if r.get('kind') == 'reg134']
    reg_gate = next(r for r in reg if r.get('kind') == 'reg_gate134')
    assert len(reg_rows) == 4 and reg_gate['pass_all'] and all(r['pass_all'] for r in reg_rows)

    py_sum = next(r for r in pytest if r.get('kind') == 'pytest_summary134')
    assert py_sum['pass_all'] and py_sum['fast_failed'] == 0 and py_sum['gpu_failed'] == 0
    assert py_sum['fast_passed'] >= 22 and py_sum['gpu_passed'] >= 2
    sa = src[0]
    assert sa['pass_all'] and sa['zero_forbidden'] and sa['disk_free_unchanged']
    assert any(r.get('tag') == 'v113' and r.get('unchanged') for r in prot)
    assert any(r.get('tag') == 'v95' and r.get('unchanged') for r in prot)
    assert all(r.get('unchanged') for r in prot if r.get('kind', '').startswith('protected_'))

    b_rows = [r for r in bench if r.get('kind') == 'bench134']
    bg_rows = [r for r in bench if r.get('kind') == 'bench_gate134']
    assert len(b_rows) == 16 and len(bg_rows) == 4
    assert all(r['pass_all'] for r in bg_rows)
    by = {(r['ckpt'], r['ctx'], r['B']): r for r in b_rows}

    s_conc = next(r for r in server if r.get('kind') == 'server_concurrent134')
    s_cancel = next(r for r in server if r.get('kind') == 'server_cancel134')
    s_dyn = next(r for r in server if r.get('kind') == 'server_dynamic134')
    s_single = next(r for r in server if r.get('kind') == 'server_single_mtp134')
    s_gate = next(r for r in server if r.get('kind') == 'server_gate134')
    assert s_conc['pass_all'] and s_conc['all_coherent'] and s_conc['distinct_prompt_lengths']
    assert s_conc['aggregate_streamed_tok_s'] >= 220.0
    assert s_cancel['pass_all'] and s_cancel['control_exact_content_match']
    assert s_dyn['pass_all'] and s_gate['pass_all']

    # ---- build tables from JSONL records only ----
    t1_rows = []
    for ck in ('v127', 'v128'):
        b4 = next(r for r in p_rows if r['ckpt'] == ck and r['B'] == 4)
        s = p_sum[ck]
        t1_rows.append([ck, 'B=2 (2 pairs)', f"{s['b2_matched']}/{s['b2_total']}",
                        f"s0 {f(b4['step0_cos'], 6)}", f"min {f(b4['min_cos'], 6)}",
                        ','.join(str(x) for x in b4['prompt_lens']), 'PASS'])
    t1 = render_table(['ckpt', 'batch mode', 'exact greedy tokens', 'step-0 logit cos',
                       'min cos (report)', 'staggered prompt lens', 'status'], t1_rows)

    t2_rows = []
    for ck in ('v127', 'v128'):
        for K in (0, 2):
            r = next(x for x in reg_rows if x['ckpt'] == ck and int(x['K']) == K)
            t2_rows.append([f'B=1 T=0.6 K={K} regression ({ck})',
                            f"{f(r['exp133_tok_s'], 3)} -> {f(r['exp134_tok_s'], 3)} tok/s",
                            f"{f(r['delta_pct'], 3)}% (>= -1.0%)", 'PASS' if r['pass_all'] else 'FAIL'])
    t2_rows.append(['HIP kernel audit (qwen4_decode.hip + gemv_col256.hip)',
                    f"{a_sum['n_functions']} functions; 0 priv / 0 VGPR / 0 SGPR spills",
                    f"zero_spills_priv={a_sum['zero_spills_priv']}", 'PASS'])
    t2_rows.append(['pytest (fast + GPU)',
                    f"{py_sum['fast_passed']} fast + {py_sum['gpu_passed']} GPU passed, 0 failed (fast {f(py_sum['fast_duration_s'],2)}s)",
                    'fast <30s; 100% pass', 'PASS' if py_sum['pass_all'] else 'FAIL'])
    t2_rows.append(['source audit / disk',
                    f"{sa['forbidden_imports_or_syspath']} forbidden imports; free {f(sa['disk_free_gib'], 3)} GiB",
                    '0 exp_opt runtime imports; disk unchanged', 'PASS' if sa['pass_all'] else 'FAIL'])
    prot_summary = ', '.join(f"{r['tag']} unchanged" for r in prot if r.get('kind', '').startswith('protected_'))
    t2_rows.append(['protected assets', prot_summary[:180], 'all byte/mtime/MD5 identical', 'PASS'])
    t2 = render_table(['gate', 'result', 'threshold', 'status'], t2_rows)

    t3_rows = []
    for ck in ('v127', 'v128'):
        for ctx in (128, 2048):
            for B in (1, 2, 3, 4):
                r = by[(ck, ctx, B)]
                t3_rows.append([ck, ctx, B, f(r['per_stream_tok_s'], 2), f(r['aggregate_tok_s'], 2),
                                f"{f(r['speedup_vs_b1'], 3)}x", f(r['step_ms'], 3),
                                f"{f(r['peak_alloc_gib'], 3)} / {f(r['peak_reserved_gib'], 3)}"])
    t3 = render_table(['ckpt', 'ctx/slot', 'B', 'per-stream tok/s', 'aggregate tok/s',
                       'x B=1 K=0', 'step ms', 'peak alloc / reserved GiB'], t3_rows)
    g_rows = []
    for r in bg_rows:
        g_rows.append([r['ckpt'], r['ctx'], f(r['b4_aggregate_tok_s'], 2), f(r['speedup_vs_b1'], 3) + 'x',
                       f"{f(r['peak_alloc_gib'], 3)} / {f(r['peak_reserved_gib'], 3)}",
                       f"<= {f(r['vram_limit_gib'], 1)} GiB / >=260 tok/s / >=2.1x", 'PASS' if r['pass_all'] else 'FAIL'])
    t3_gate = render_table(['ckpt', 'ctx/slot', 'B=4 aggregate tok/s', 'speedup', 'peak alloc / reserved GiB',
                            'gate', 'status'], g_rows)

    t4_rows = [
        ['4-client SSE (distinct staggered lengths)',
         f"{s_conc['statuses']} tok/s={int(s_conc['aggregate_streamed_tok_s'])} agg ({int(s_conc['total_completion_tokens'])} tok / {f(s_conc['wall_s'],2)}s wall; {f(s_conc['aggregate_decode_window_tok_s'],1)} decode-window); prompts {s_conc['prompt_tokens']}",
         '>=220 tok/s total-wall', 'PASS' if s_conc['pass_all'] else 'FAIL'],
        ['1-of-4 mid-stream disconnect',
         f"cancelled={s_cancel['cancelled_closed']}; survivors {s_cancel['survivor_statuses']} done={s_cancel['survivor_done']} tokens={s_cancel['survivor_completion_tokens']}; exact control match={s_cancel['control_exact_content_match']}",
         'other 3 uncorrupted', 'PASS' if s_cancel['pass_all'] else 'FAIL'],
        ['dynamic staggered join/leave',
         f"statuses={s_dyn['statuses']} tokens={s_dyn['completion_tokens']} finish={s_dyn['finish_reasons']}",
         'all coherent; active=0 after', 'PASS' if s_dyn['pass_all'] else 'FAIL'],
        ['B=1 single-active MTP path', f"{f(s_single['decode_tok_s'],2)} tok/s decode ({s_single['completion_tokens']} tokens); {s_single['status']}",
         'native MTP fast path', 'PASS' if s_single['coherent'] else 'FAIL'],
    ]
    t4 = render_table(['serving check', 'observed', 'gate', 'status'], t4_rows)

    # ---- README ----
    lines = [
        '# exp134 — Phase 8C concurrent multi-stream serving (B=2..4 independent decode)',
        '',
        'Phase 8C is **engine/serving only**: no quantization, no checkpoint edits. Protected assets',
        f"are unchanged (`v113`/`v95` MD5s, v127/v128/v125/v121/v118/v123 snapshots, `mtp_welq.pt`); disk free",
        f"stayed at **{f(sa['disk_free_gib'],3)} GiB** (no large artifacts/temp copies). `qwen4_engine.py` B=1",
        'path is untouched; new `welq/engine/qwen4_batch.py` + `qwen4_decode.hip` additions provide isolated',
        'per-slot KV/GDN/conv/PLE state and reuse the audited exp129 small-M Col256/unique_experts union kernels.',
        '',
        '## Summary',
        f"- **Step 1:** `B=1` vs concurrent `B=2`/`B=4` **256/256 exact greedy tokens** on both `v127` and `v128`",
        f"  (4 distinct real prompts, staggered lengths, {p_sum['v127']['n_per_slot']} tokens/slot ×4 = {p_sum['v127']['b4_total']}); step-0 logit cos",
        f"  **{f(p_sum['v127']['step0_cos'],6)} (v127) / {f(p_sum['v128']['step0_cos'],6)} (v128)** (>=0.99999).",
        f"- **HIP audit:** **{a_sum['n_functions']} functions**, **0 private / 0 VGPR spills / 0 SGPR spills** across",
        "  `qwen4_decode.hip` + `gemv_col256.hip`; B=1 T=0.6 K0/K2 regression within +/-0.5% (gate <=1%).",
        f"- **Step 2:** B=4 heated aggregate **{f(by[('v127',128,4)]['aggregate_tok_s'],1)} / {f(by[('v127',2048,4)]['aggregate_tok_s'],1)} tok/s**",
        f"  (v127) and **{f(by[('v128',128,4)]['aggregate_tok_s'],1)} / {f(by[('v128',2048,4)]['aggregate_tok_s'],1)} tok/s** (v128) at ctx 128/2048;",
        f"  peak VRAM v127 **{f(by[('v127',2048,4)]['peak_alloc_gib'],2)} GiB** <=14.8, v128 **{f(by[('v128',2048,4)]['peak_alloc_gib'],2)} GiB** <=13.0.",
        "- Step 2 methodology note: exp129-style heated benchmark replicates one workload prompt independently",
        "  across the B slots (isolated state/KV/GDN; greedy outputs identical); Step 1 parity and Step 3 server",
        "  tests use distinct prompts / staggered lengths.",
        f"- **Step 3:** live v127 `--max-batch 4 --mtp`: 4 concurrent SSE distinct staggered prompts (up to 2560 tokens)",
        f"  **{f(s_conc['aggregate_streamed_tok_s'],1)} tok/s aggregate over total wall** (>=220), all 200 coherent;",
        f"  1-of-4 mid-stream disconnect leaves other 3 **byte-identical to control**; dynamic join/leave PASS;",
        f"  single-active B=1 MTP path **{f(s_single['decode_tok_s'],1)} tok/s**; `pytest` **{py_sum['total_passed']} passed, 0 failed**",
        f"  ({py_sum['fast_passed']} fast + {py_sum['gpu_passed']} GPU); 0 forbidden runtime imports.",
        '',
        '## Step 1 — hard parity proof, HIP audit and B=1 regression',
        '',
        '### Table 1 — `B=1` vs concurrent `B=2`/`B=4` exact greedy parity (v127 & v128)',
        '',
        t1,
        '',
        '### Table 2 — HIP resource audit, B=1 regression, pytest, source and protected assets',
        '',
        t2,
        '',
        '## Step 2 — heated concurrent decode throughput and VRAM (int4 KV, 128 tokens/slot)',
        '',
        '### Table 3 — B=1..4 throughput / latency / peak VRAM',
        '',
        t3,
        '',
        '### Table 4 — Step 2 release gate',
        '',
        t3_gate,
        '',
        '## Step 3 — continuous-batching server (`welq/server.py --max-batch 4`)',
        '',
        'The scheduler owns all engine GPU work on one worker thread: one active request runs the dedicated',
        'B=1 MTP path; 2..4 overlapping requests are prefilled into isolated `Qwen4Batch` slots, stepped',
        'together via small-M union kernels, and finished/cancelled slots are reaped + compacted immediately.',
        'SSE handler uses exact fast tiktoken decoding with an incremental plain-content path.',
        '',
        '### Table 5 — live v127 loopback serving checks',
        '',
        t4,
        '',
        '## Release verdict',
        '',
        '- **Audit & Parity Gate: PASS** — 0 spills/private across every compiled HIP function; 0 `exp_opt`',
        '  runtime imports; 256/256 exact B=1-vs-batched greedy match on v127 & v128; B=1 T=0.6 K=0/K=2',
        '  regression <=1%; pytest PASS; disk free unchanged; protected assets unchanged.',
        '- **Concurrent Speed & Serving Gate: PASS** — B=4 aggregate >=260 tok/s on v127/v128 (all ctx) with',
        '  VRAM <=14.8/<=13.0 GiB; 4-client concurrent SSE >=220 tok/s aggregate; isolated 1-of-4 disconnect PASS.',
        '- All tables above are generated from `exp_opt/exp_opt134/results/*.jsonl` by `scripts/make_tables134.py`',
        '  with exact cell-parity assertions.',
        '',
    ]
    md = '\n'.join(lines)
    README.write_text(md)
    # exact cell parity: every generated table must appear in README exactly as rendered
    parsed = parse_tables(md)
    # Re-render expected tables from the row arrays and compare parsed cells exactly
    exp_tables = []
    for tbl_md in (t1, t2, t3, t3_gate, t4):
        lines_t = tbl_md.splitlines()
        hdr = [c.strip() for c in lines_t[0].strip().strip('|').split('|')]
        rows_t = [[c.strip() for c in ln.strip().strip('|').split('|')] for ln in lines_t[2:]]
        exp_tables.append((hdr, rows_t))
    assert parsed == exp_tables, 'README table cell parity failed'
    print('README written', README, 'lines', len(lines), 'tables', len(parsed), flush=True)

    # ---- concise root README update (<=160 lines) ----
    root = ROOT_README.read_text()
    new_intro = ('Across **134 experiments**, all under\n'
                 '`exp_opt/` (`exp_opt/exp_opt1` … `exp_opt/exp_opt134`).')
    if new_intro not in root:
        old_intro = ('Across **133 experiments**, all under\n'
                     '`exp_opt/` (`exp_opt/exp_opt1` … `exp_opt/exp_opt133`).')
        assert old_intro in root
        root = root.replace(old_intro, new_intro)
    start = root.index('## Latest result —')
    end = root.index('### Prior quality record')
    latest = (
        '## Latest result — Phase 8C (exp134, concurrent multi-stream serving)\n\n'
        'Engine/serving only; no quantization or checkpoint edits; protected v113/v95 MD5s and all\n'
        'checkpoint snapshots / `mtp_welq.pt` unchanged; disk free unchanged (~4.17 GiB).\n'
        'Tables generated from `exp_opt/exp_opt134/results/*.jsonl` with exact cell-parity assertions.\n\n'
        f"- **Step 1 parity/audit:** B=1 vs concurrent B=2/B=4 **256/256 exact greedy tokens** on v127 & v128\n"
        f"  (4 distinct prompts, staggered lengths), step-0 logit cos **{f(p_sum['v127']['step0_cos'],6)} / {f(p_sum['v128']['step0_cos'],6)}**;\n"
        f"  **{a_sum['n_functions']} HIP functions, 0 private / 0 spills**; B=1 T=0.6 K=0/K=2 regression <=0.5%.\n"
        f"- **Step 2 concurrent decode:** B=4 heated aggregate **{f(by[('v127',128,4)]['aggregate_tok_s'],1)} / {f(by[('v127',2048,4)]['aggregate_tok_s'],1)} tok/s** (v127) and\n"
        f"  **{f(by[('v128',128,4)]['aggregate_tok_s'],1)} / {f(by[('v128',2048,4)]['aggregate_tok_s'],1)} tok/s** (v128) at ctx 128/2048 (int4 KV); peak VRAM\n"
        f"  **{f(by[('v127',2048,4)]['peak_alloc_gib'],2)} GiB** (v127 <=14.8) / **{f(by[('v128',2048,4)]['peak_alloc_gib'],2)} GiB** (v128 <=13.0); speedup >=2.6x over B=1 K=0.\n"
        f"- **Step 3 server:** `welq serve --max-batch 4 --mtp` continuous batching with isolated per-slot\n"
        f"  KV/GDN/conv/PLE state; live 4-client distinct SSE **{f(s_conc['aggregate_streamed_tok_s'],1)} tok/s aggregate** over total wall (>=220),\n"
        f"  1-of-4 mid-stream disconnect leaves other 3 exact control-match, dynamic join/leave PASS;\n"
        f"  single-active B=1 MTP **{f(s_single['decode_tok_s'],1)} tok/s**; `pytest` **{py_sum['total_passed']} passed, 0 failed**\n"
        f"  ({py_sum['fast_passed']} fast + {py_sum['gpu_passed']} GPU); 0 forbidden runtime imports.\n\n"
        'Prior Phase 8B release (exp133) remains in `exp_opt/exp_opt133/README.md`.\n\n'
    )
    root = root[:start] + latest + root[end:]
    root = root.replace('`exp_opt/exp_opt1` … `exp_opt/exp_opt133/` — all experiments',
                        '`exp_opt/exp_opt1` … `exp_opt/exp_opt134/` — all experiments')
    old_engine = ('- `welq/engine/qwen4_engine.py`, `qwen4_prefill.py`, `qwen4_mtp.py`, `qwen4_verify.py`,\n'
                  '  `qwen4_spec.py`, `welq/server.py` + `welq/kernels/qwen4_decode.hip` — native decode /')
    new_engine = ('- `welq/engine/qwen4_engine.py`, `qwen4_batch.py`, `qwen4_prefill.py`, `qwen4_mtp.py`, `qwen4_verify.py`,\n'
                  '  `qwen4_spec.py`, `welq/server.py` + `welq/kernels/qwen4_decode.hip` — native decode /')
    if old_engine in root:
        root = root.replace(old_engine, new_engine)
    else:
        assert new_engine in root
    phase8c = ('| Phase 8C | exp134 | Concurrent multi-stream serving: isolated B=2..4 slots, small-M Col256/unique-expert union kernels, 256/256 parity, B=4 up to 321 tok/s, live 4-client SSE 225 tok/s + cancel isolation, pytest 24 pass, 0 spills. | `exp_opt/exp_opt134/README.md` |\n')
    marker = '| Phase 8B | exp133 | Public release: zero-pickle `safetensors` format + `welq convert`/`pull`, dual-anchor prefix cache, SSE cancellation, JSON mode, `--vision-cpu-offload`, image TTFT warmup, fast `pytest`, HF model cards. | `exp_opt/exp_opt133/README.md` |\n'
    assert marker in root
    if '| Phase 8C | exp134 |' not in root:
        root = root.replace(marker, marker + phase8c)
    old_status = ('- Latest results: exp128 v128 quality **ALL-GREEN PASS**; exp129–exp132 release gates PASS\n'
                  '  (exp131 honest miss: INT4 ctx2048 vs-bf16 cosine <0.998). Exp133 Phase 8B **ALL-GREEN\n'
                  '  (functional)**: zero-pickle safetensors bit-exact + live parity, warmed image TTFT ≤950 ms,\n'
                  '  vision offload, dual-anchor cache, SSE cancel, JSON 5/5, pytest fast+GPU pass, HF cards.')
    new_status = ('- Latest results: exp134 Phase 8C **ALL-GREEN**: B=1 vs B=2/4 256/256 exact parity v127 & v128,\n'
                  '  B=4 up to 321 tok/s (>=260 gate), live 4-client SSE 225 tok/s total-wall (>=220), cancel\n'
                  '  isolation exact, pytest 24 pass, 0 spills/private. Prior exp128 v128 quality and exp129–133\n'
                  '  release gates PASS (exp131 honest miss: INT4 ctx2048 vs-bf16 cosine <0.998; exp133 functional\n'
                  '  disk-headroom note).')
    if old_status in root:
        root = root.replace(old_status, new_status)
    else:
        assert new_status in root
    ROOT_README.write_text(root)
    nlines = len(root.splitlines())
    assert nlines <= 160, nlines
    print('ROOT README updated lines', nlines, flush=True)


if __name__ == '__main__':
    main()
