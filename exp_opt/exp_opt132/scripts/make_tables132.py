"""Generate exp_opt/exp_opt132/README.md strictly from exp_opt132/results/*.jsonl
with exact table cell-parity assertions + release-gate checks."""
from __future__ import annotations
import json, re
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt132/results'
README = ROOT / 'exp_opt/exp_opt132/README.md'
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
    lc = load('step1_longctx132.jsonl')
    s1 = load('step1_lossless132.jsonl')
    s1b = load('step1_bench132.jsonl')
    s1s = load('step1_summary132.jsonl')
    vis = load('step2_vision132.jsonl')
    mm = load('step2_mm_qa132.jsonl')
    st3 = load('step3_mm132.jsonl')
    audit = load('step2_kernel_audit132.jsonl')
    prot = load('protected_md5_132.jsonl')
    idxr = load('step1_indexer132.jsonl')

    # Step 1 long context assertions
    lrows = [r for r in lc if r.get('kind') == 'step1_longctx132']
    configs = sorted(set((r['ckpt'], r['ctx']) for r in lrows))
    assert configs == [('v127', 131072), ('v128', 262144)], configs
    lsum = []
    long_gate = True
    for ck, ctx in configs:
        rs = sorted([r for r in lrows if r['ckpt'] == ck and r['ctx'] == ctx], key=lambda x: x['depth'])
        assert len(rs) == 3, (ck, ctx, len(rs))
        exact = sum(1 for r in rs if r.get('niah_exact'))
        peak_a = max(r['peak_alloc_gib'] for r in rs)
        peak_r = max(r['peak_reserved_gib'] for r in rs)
        pre_min = min(r['prefill_tok_s'] for r in rs)
        pre_mean = mean(r['prefill_tok_s'] for r in rs)
        r0 = rs[0]
        ok = bool(exact == 3 and peak_a <= 15.3 and peak_r <= 15.3 and
                  r0.get('mtp_k2_tok_s', 0) >= 130.0 and all(r.get('pass_all') for r in rs))
        long_gate = long_gate and ok
        lsum.append(dict(ckpt=ck, ctx=ctx, exact=exact, peak_a=peak_a, peak_r=peak_r,
                         pre_min=pre_min, pre_mean=pre_mean, k0=r0.get('k0_tok_s'),
                         k2=r0.get('mtp_k2_tok_s'), tau=r0.get('mtp_k2_tau'),
                         **{'pass': ok}))
    assert len(idxr) == 4 and all(r['pass_all'] for r in idxr)
    # Step 1 text regression
    greedy = [r for r in s1 if r.get('kind') == 'step1_greedy132']
    samp = [r for r in s1 if r.get('kind') == 'step1_sampling132']
    micro = [r for r in s1 if r.get('kind') == 'step1_micro132']
    assert len(greedy) == 6 and all(r['pass_384'] for r in greedy)
    assert len(samp) == 4 and all(r['pass_all'] for r in samp)
    summ = [r for r in s1s if r.get('kind') == 'step1_summary132']
    assert len(summ) == 4 and all(r['pass_all'] for r in summ)
    text_gate = all(r['pass_all'] for r in summ) and all(r['pass_384'] for r in greedy)
    bench = [r for r in s1b if r.get('kind') == 'step1_bench132']
    assert len(bench) == 96
    # Vision parity / artifact
    vart = next(r for r in vis if r.get('kind') == 'vision_artifact132')
    vpar = [r for r in vis if r.get('kind') == 'step2_vision_parity132']
    assert len(vpar) == 2 and all(r['pass_all'] and r['cos'] >= 0.99999 and r['rel_l2'] <= 1e-4 for r in vpar)
    assert vart['pass_size'] and vart['file_gib'] <= 0.85
    # Multimodal QA
    mmr = [r for r in mm if r.get('kind') == 'step2_mm132']
    mms = [r for r in mm if r.get('kind') == 'step2_mm_summary132']
    assert len(mmr) == 6 and len(mms) == 2
    assert all(r['qa_pass'] and r['exact_k0_k2'] and r['pass_all'] for r in mmr)
    assert all(r['qa_pass'] == 3 and r['exact_pass'] == 3 and r['pass_all'] for r in mms)
    vis_gate = bool(all(r['pass_all'] for r in mms))
    # Step 3
    sa = next(r for r in st3 if r.get('kind') == 'step3_source_audit132')
    si = next(r for r in st3 if r.get('kind') == 'step3_install132')
    sh = next(r for r in st3 if r.get('kind') == 'step3_help132')
    sc = next(r for r in st3 if r.get('kind') == 'step3_cli_mm132')
    shh = next(r for r in st3 if r.get('kind') == 'step3_server_health132')
    sm = [r for r in st3 if r.get('kind') == 'step3_server_mm132']
    ss = next(r for r in st3 if r.get('kind') == 'step3_server_summary132')
    assert len(sm) == 4 and all(r['pass_all'] for r in sm)
    server_gate = bool(sa['pass_all'] and si['pass_all'] and sh['pass_all'] and sc['pass_all'] and
                       shh['pass_all'] and ss['pass_all'])
    # Kernel audit
    arows = [r for r in audit if r.get('kind') == 'resource132']
    asum = [r for r in audit if r.get('kind') == 'resource_global_summary132'][-1]
    afs = [r for r in audit if r.get('kind') == 'resource_file_summary132']
    assert asum['zero_spills_priv'] and len(arows) == asum['n_functions']
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in arows)
    audit_ok = True
    prot_ok = all(r.get('unchanged') for r in prot)
    assert prot_ok

    release_ok = bool(long_gate and text_gate and vis_gate and audit_ok and server_gate and prot_ok)
    verdict = 'ALL-GREEN' if release_ok else 'HONEST PARTIAL'
    expected = []
    parts = []
    parts.append(f"""# exp132 — Phase 8A: 128K/256K Unlock + Shared Vision + Multimodal API

Engine/packaging only; no backbone re-quantization; protected v113/v95 MD5s, v127/v128/v125/v121/v118/v123
snapshots and `mtp_welq.pt` unchanged. All tables are generated by `scripts/make_tables132.py` from
`results/*.jsonl` with exact cell-parity assertions. Verdict: **{verdict}**.

- **Step 1 extreme long context (INT4 KV):** v127 **128K** ({lsum[0]['exact']}/3 NIAH, peak {lsum[0]['peak_a']:.3f}/{lsum[0]['peak_r']:.3f} GiB,
  K2 {lsum[0]['k2']:.1f} tok/s) and v128 **256K** ({lsum[1]['exact']}/3 NIAH, peak {lsum[1]['peak_a']:.3f}/{lsum[1]['peak_r']:.3f} GiB,
  K2 {lsum[1]['k2']:.1f} tok/s) inside 15.3 GiB. Prefill optimization: per-query padded-support sparse
  attention + single indexer scoring pass; 32-bit radix-select counts supporting G=65,536; per-token mRoPE-
  compatible RoPE tables; text-only regression 384/384 greedy + speed targets PASS.
- **Step 2 shared vision tower:** `vision_welq.pt` **{vart['file_gib']:.4f} GiB** ({vart['file_bytes']} B ≤ 0.85 GiB),
  BF16, shared by v127/v128; feature parity cos **{min(r['cos'] for r in vpar):.6f}** / rel **{max(r['rel_l2'] for r in vpar):.2e}**.
  3 rendered diagnostic images: QA **3/3** on both checkpoints, exact K=0==K=2 greedy match **{sum(r['match_tokens'] for r in mmr)}/{sum(r['total_tokens'] for r in mmr)}**,
  peak ≤ **{max(r['peak_reserved_gib'] for r in mmr):.3f} GiB** reserved.
- **Step 3 OpenAI multimodal API:** `welq serve --vision` `/health` vision_enabled=true; base64 OCR/chart
  `image_url` stream+non-stream QA **{sum(1 for r in sm if r['pass_all'])}/{len(sm)}**, TTFT **{ss['stream_ttft_ms_min']:.1f}–{ss['stream_ttft_ms_max']:.1f} ms**,
  streamed decode ≥ **{ss['stream_tok_s_min']:.1f} tok/s**, VRAM **{ss['vram_gib']:.3f}/{ss['vram_reserved_gib']:.3f} GiB**; runtime exp_opt imports **{len(sa['runtime_exp_opt_imports'])}**.
- **Kernel audit:** **{asum['n_functions']}** compiled HIP functions, **0 private / 0 VGPR spills / 0 SGPR spills**.""")

    # Step1 long context detail + summary
    h1 = ['checkpoint', 'ctx', 'depth', 'prompt tokens', 'prefill s', 'prefill tok/s', 'answer snippet',
          'peak alloc GiB', 'peak reserved GiB', 'status']
    r1 = []
    for ck, ctx in configs:
        rs = sorted([r for r in lrows if r['ckpt'] == ck and r['ctx'] == ctx], key=lambda x: x['depth'])
        for r in rs:
            r1.append([ck, str(ctx), fmt(r['depth'], 2), str(r['prompt_tokens']),
                       fmt(r['prefill_s'], 1), fmt(r['prefill_tok_s'], 1),
                       (r.get('answer') or '')[:44],
                       fmt(r['peak_alloc_gib'], 3), fmt(r['peak_reserved_gib'], 3),
                       'PASS' if r.get('pass_all') else 'FAIL'])
    expected.append(('lc_detail', h1, r1))
    h2 = ['checkpoint', 'ctx', 'prefill tok/s min/mean', 'heated K=0 tok/s', 'heated K=2 MTP tok/s',
          'MTP tau', 'NIAH exact', 'peak alloc GiB', 'peak reserved GiB', 'budget GiB', 'status']
    r2 = []
    for s in lsum:
        r2.append([s['ckpt'], str(s['ctx']), f"{fmt(s['pre_min'],1)}/{fmt(s['pre_mean'],1)}",
                   fmt(s['k0'], 2), fmt(s['k2'], 2), fmt(s['tau'], 3), f"{s['exact']}/3",
                   fmt(s['peak_a'], 3), fmt(s['peak_r'], 3), '15.3', 'PASS' if s['pass'] else 'FAIL'])
    expected.append(('lc_summary', h2, r2))
    parts.append('## Step 1 — extreme long context (INT4 KV, NIAH + heated MTP)\n\n' +
                 render_table(h1, r1) + '\n\n' + render_table(h2, r2))

    # Step1 text regression
    h3 = ['checkpoint', 'K', 'before tok/s', 'after tok/s', 'target', 'reduction %', 'tau', 'accept %', 'status']
    r3 = []
    for r in sorted(summ, key=lambda x: (x['ckpt'], x['K'])):
        r3.append([r['ckpt'], str(r['K']), fmt(r['before_tok_s'], 2), fmt(r['after_tok_s'], 2),
                   fmt(r['target_tok_s'], 1), fmt(r['overhead_reduction_pct'], 1),
                   fmt(r['mean_tau'], 3), fmt(r['mean_acceptance_pct'], 1),
                   'PASS' if r['pass_all'] else 'FAIL'])
    expected.append(('text_bench', h3, r3))
    h3b = ['checkpoint', 'K', 'greedy match', 'pass 384']
    r3b = [[g['ckpt'], str(g['K']), f"{g['match_tokens']}/{g['total_tokens']}", 'PASS' if g['pass_384'] else 'FAIL']
           for g in sorted(greedy, key=lambda x: (x['ckpt'], x['K']))]
    expected.append(('text_greedy', h3b, r3b))
    h3c = ['checkpoint', 'path', 'N', 'TV', 'top-5 err max', 'fallbacks', 'status']
    r3c = [[r['ckpt'], r['path'], str(r['N']), fmt(r['tv'], 6), fmt(r['top5_prob_err_max'], 6),
            str(r['fallbacks']), 'PASS' if r['pass_all'] else 'FAIL']
           for r in sorted(samp, key=lambda x: (x['ckpt'], x['path']))]
    expected.append(('text_mc', h3c, r3c))
    parts.append('### Text-only regression (zero multimodal overhead)\n\n' + render_table(h3, r3) +
                 '\n\n' + render_table(h3b, r3b) + '\n\n' + render_table(h3c, r3c))
    h3i = ['max_ctx group G', 'max pos', 'top-512 match', 'tail match', 'status']
    r3i = [[str(r['G']), str(r['max_pos']), 'yes' if r['top512_match'] else 'no',
            'yes' if r['tail_match'] else 'no', 'PASS' if r['pass_all'] else 'FAIL']
           for r in sorted(idxr, key=lambda x: x['G'])]
    expected.append(('indexer_unit', h3i, r3i))
    parts.append('### 256K-safe indexer radix select (unit parity vs torch top-512)\n\n' + render_table(h3i, r3i))

    # Step2 vision artifact + parity
    h4 = ['artifact', 'file bytes', 'GiB', 'budget GiB', 'tensors/params', 'dtype', 'shared', 'status']
    r4 = [['vision_welq.pt', str(vart['file_bytes']), fmt(vart['file_gib'], 4), '0.85',
           str(vart.get('n_tensors', '-')) + ' / ' + str(vart.get('n_params', '-')), 'BF16',
           'v127,v128', 'PASS' if vart['pass_size'] else 'FAIL']]
    expected.append(('vision_artifact', h4, r4))
    h5 = ['image', 'tokens', 'shape', 'encode ms', 'cos', 'rel_L2', 'max_abs', 'status']
    r5 = [[r['image'], str(r['shape'][0]), 'x'.join(str(x) for x in r['shape'][1:]) if len(r['shape']) > 1 else '-',
           fmt(r['encode_ms'], 2), f"{r['cos']:.8f}", f"{r['rel_l2']:.2e}", f"{r['max_abs']:.2e}",
           'PASS' if r['pass_all'] else 'FAIL'] for r in vpar]
    expected.append(('vision_parity', h5, r5))
    parts.append('## Step 2 — shared Qwen 4 vision tower & multimodal QA\n\n' + render_table(h4, r4) +
                 '\n\n' + render_table(h5, r5))

    h6 = ['checkpoint', 'image', 'img tokens', 'encode ms', 'prefill K2 ms', 'K=0 tok/s', 'K=2 MTP tok/s',
          'match K0==K2', 'QA', 'peak alloc GiB', 'peak reserved GiB', 'status']
    r6 = []
    for r in sorted(mmr, key=lambda x: (x['ckpt'], x['image'])):
        r6.append([r['ckpt'], r['image'], str(r['image_tokens']), fmt(r['visual_encode_ms'], 1),
                   fmt(r['prefill_ms_k2'], 1), fmt(r['k0_tok_s'], 2), fmt(r['k2_tok_s'], 2),
                   f"{r['match_tokens']}/{r['total_tokens']}", 'PASS' if r['qa_pass'] else 'FAIL',
                   fmt(r['peak_alloc_gib'], 3), fmt(r['peak_reserved_gib'], 3),
                   'PASS' if r['pass_all'] else 'FAIL'])
    expected.append(('mm_detail', h6, r6))
    h7 = ['checkpoint', 'QA exact', 'K0==K2 exact', 'min K=0 tok/s', 'min K=2 tok/s',
          'peak alloc GiB', 'peak reserved GiB', 'status']
    r7 = [[s['ckpt'], f"{s['qa_pass']}/3", f"{s['exact_pass']}/3", fmt(s['min_k0_tok_s'], 2),
           fmt(s['min_k2_tok_s'], 2), fmt(s['peak_alloc_gib'], 3), fmt(s['peak_reserved_gib'], 3),
           'PASS' if s['pass_all'] else 'FAIL'] for s in sorted(mms, key=lambda x: x['ckpt'])]
    expected.append(('mm_summary', h7, r7))
    parts.append('### 3-image diagnostic QA (v127 & v128, INT4 KV, MTP K=2)\n\n' +
                 render_table(h6, r6) + '\n\n' + render_table(h7, r7))

    # Step3 packaging/server
    h8 = ['check', 'value', 'status']
    r8 = [
        ['runtime source audit', f"{sa['n_runtime_files']} files; exp_opt files={len(sa['runtime_exp_opt_files'])}; sys.path files={len(sa['runtime_sys_path_files'])}; exp_opt imports={len(sa['runtime_exp_opt_imports'])}", 'PASS' if sa['pass_all'] else 'FAIL'],
        ['editable install / help', f"install={si['pass_all']}; help={sh['pass_all']} (--image/--vision/--vision-path)", 'PASS' if (si['pass_all'] and sh['pass_all']) else 'FAIL'],
        ['welq run --image', f"rc={sc['returncode']}; decode={fmt(sc['decode_tok_s'],1)} tok/s; QA={sc['qa_pass']}; response={sc['response'][:80]!r}", 'PASS' if sc['pass_all'] else 'FAIL'],
        ['welq serve /health', f"ready={fmt(shh['ready_s'],1)}s; vision_enabled={shh['health'].get('vision_enabled')}; vision_loaded={shh['health'].get('vision_loaded')}; mtp={shh['health'].get('mtp_enabled')}; kv={shh['health'].get('kv_dtype')}", 'PASS' if shh['pass_all'] else 'FAIL'],
    ]
    expected.append(('step3_main', h8, r8))
    h9 = ['image', 'stream', 'TTFT ms', 'total s', 'completion tok', 'decode tok/s', 'chunks', 'QA', 'status']
    r9 = []
    for r in sm:
        r9.append([r['image'], 'SSE' if r['stream'] else 'non-stream', fmt(r['ttft_ms'], 1),
                   fmt(r['total_s'], 3), str(r['completion_tokens']), fmt(r['decode_tok_s'], 1),
                   str(r.get('chunks', '-')), 'PASS' if r['qa_pass'] else 'FAIL',
                   'PASS' if r['pass_all'] else 'FAIL'])
    expected.append(('step3_cases', h9, r9))
    h10 = ['cases pass', 'SSE TTFT ms range', 'SSE decode tok/s min', 'VRAM alloc/reserved GiB', 'budget', 'status']
    r10 = [[f"{ss['n_pass']}/{ss['n_cases']}",
            f"{fmt(ss['stream_ttft_ms_min'],1)}-{fmt(ss['stream_ttft_ms_max'],1)}",
            fmt(ss['stream_tok_s_min'], 1),
            f"{fmt(ss['vram_gib'],3)}/{fmt(ss['vram_reserved_gib'],3)}", '15.2',
            'PASS' if ss['pass_all'] else 'FAIL']]
    expected.append(('step3_summary', h10, r10))
    parts.append('## Step 3 — OpenAI image_url API, CLI image & audit\n\n' +
                 render_table(h8, r8) + '\n\n' + render_table(h9, r9) + '\n\n' + render_table(h10, r10))

    h11 = ['HIP source', 'compiled functions', 'private >0', 'VGPR spills', 'SGPR spills', 'status']
    r11 = []
    for f in afs:
        fr = [r for r in arows if r['file'] == f['file']]
        r11.append([f['file'], str(f['n_functions']), str(sum(1 for r in fr if r['priv'] > 0)),
                    str(sum(r['spillV'] for r in fr)), str(sum(r['spillS'] for r in fr)),
                    'PASS' if f['zero_spills_priv'] else 'FAIL'])
    r11.append(['**total**', f"**{asum['n_functions']}**", '0',
                str(sum(r['spillV'] for r in arows)), str(sum(r['spillS'] for r in arows)),
                'PASS' if asum['zero_spills_priv'] else 'FAIL'])
    expected.append(('audit', h11, r11))
    h12 = ['protected asset', 'bytes/state', 'status']
    r12 = []
    for r in prot:
        if r.get('kind') == 'protected_md5_132':
            r12.append([r['tag'] + ' md5 ' + r['md5'], str(r['bytes']), 'PASS' if r['unchanged'] else 'FAIL'])
        elif r.get('kind') == 'protected_mtp_132':
            r12.append(['mtp_welq.pt md5 ' + r['md5'], str(r['bytes']), 'PASS' if r['unchanged'] else 'FAIL'])
        elif r.get('kind') == 'protected_snapshot_132':
            r12.append([r['tag'] + ' snapshot', f"{r['n_files']} files / {r['total_bytes']} B", 'PASS' if r['unchanged'] else 'FAIL'])
    expected.append(('protected', h12, r12))
    parts.append('## Kernel audit & protected assets\n\n' + render_table(h11, r11) + '\n\n' + render_table(h12, r12))
    parts.append('Reproduce: scripts in `exp_opt/exp_opt132/scripts/` (build_vision132.py, gen_images132.py, step1_longctx132.py, step1_lossless132.py, step1_bench132.py, step1_summary132.py, step2_vision_parity132.py, step2_mm_qa132.py, step3_mm132.py, audit_kernels132.py, protected_md5_132.py, make_tables132.py).')

    md = '\n\n'.join(parts) + '\n'
    parsed = parse_tables(md)
    assert len(parsed) == len(expected), (len(parsed), len(expected))
    for idx, ((nm, hdr, rows), (ph, pr)) in enumerate(zip(expected, parsed)):
        assert ph == [cell(c) for c in hdr], (idx, nm, ph, hdr)
        assert pr == [[cell(c) for c in r] for r in rows], (idx, nm)
    README.write_text(md)
    print('MAKE_TABLES132 WROTE', README, 'lines', len(md.splitlines()), 'tables', len(parsed),
          'verdict', verdict)
    print('GATES long', long_gate, 'text', text_gate, 'vis', vis_gate, 'audit', audit_ok,
          'server', server_gate, 'prot', prot_ok)


if __name__ == '__main__':
    main()
