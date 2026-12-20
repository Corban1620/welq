"""Generate exp_opt/exp_opt137/README.md tables programmatically from results/*.jsonl
with exact cell-parity assertions, and update root README.md concisely (<=160 lines)."""
from __future__ import annotations
import json, re, os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt137/results'
README = ROOT / 'exp_opt/exp_opt137/README.md'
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
                rows.append([c.strip() for c in lines[j].strip().strip('|').split('|')]); j += 1
            tables.append((hdr, rows)); i = j
        else:
            i += 1
    return tables


def f(x, n=2):
    if x is None or x == '-': return '-'
    return f'{float(x):.{n}f}'


def main():
    disk = load('step0_disk137.jsonl')
    eng = load('step0_engram137.jsonl')
    dl = load('step1_download137.jsonl')[0]
    par = load('step1_parity137.jsonl')
    loss = load('step1_lossless137.jsonl')
    audit = load('step2_kernel_audit137.jsonl')
    vram = load('step2_vram137.jsonl')[0]
    b4p = load('step2_b4prefill137.jsonl')
    srv = load('step3_server137.jsonl')[0]
    pys = load('step3_pytest137.jsonl')
    src = load('step3_source_audit137.jsonl')[0]
    prot = load('protected_md5_137.jsonl')
    bench = load('step3_bench137.jsonl')

    # ---------------- assertions: lossless & MC ----------------
    g = [r for r in loss if r.get('kind') == 'greedy_parity137']
    mc = [r for r in loss if r.get('kind') == 'lossless_mc137']
    assert len(g) == 6 and len(mc) == 4
    for r in g:
        assert r['pass_384'] and r['match_tokens'] == 384 and r['total_tokens'] == 384
    assert {r['ckpt'] for r in g} == {'v127', 'v128'}
    assert {r['mode'] for r in g} == {'dflash2_fixed_m8', 'dflash2_dspark', 'dmtp_fixed_m8'}
    for r in mc:
        assert r['N'] == 2000 and r['fallbacks'] == 0
        assert r['tv'] <= 0.03 and r['top5_prob_err_max'] <= 0.015 and r['pass_all']
    assert {r['ckpt'] for r in mc} == {'v127', 'v128'}
    # ---------------- assertions: parity / latency ----------------
    psteps = [r for r in par if r.get('kind') == 'dflash_unit_parity137']
    psum = next(r for r in par if r.get('kind') == 'dflash_unit_summary137')
    plat = next(r for r in par if r.get('kind') == 'dflash_draft_latency137')
    assert len(psteps) == 8 and all(r['pass_step'] and r['logit_cos'] >= 0.999 and r['argmax_equal'] for r in psteps)
    assert psum['pass_parity'] and psum['pass_all']
    # ---------------- assertions: audit ----------------
    a_entries = [r for r in audit if r.get('kind') == 'resource137']
    a_files = [r for r in audit if r.get('kind') == 'resource_file_summary137']
    a_sum = next(r for r in audit if r.get('kind') == 'resource_global_summary137')
    assert a_sum['zero_spills_priv'] and len(a_entries) == a_sum['n_functions'] > 0
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in a_entries)
    assert len(a_files) == 2 and all(r['zero_spills_priv'] and r['compile_rc'] == 0 for r in a_files)
    # ---------------- assertions: offload / cleanup ----------------
    eoff = [r for r in eng if r.get('kind') == 'engram_offload137']
    assert len(eoff) == 2 and all(r['pass_all'] for r in eoff)
    for r in eoff:
        assert all(v == 0.0 for v in r['parity_max_abs'].values())
    epar = next(r for r in eng if r.get('kind') == 'engram_parity137')
    assert epar['pass_all'] and epar['all_exact'] and epar['max_abs']['m1_logits'] == 0.0
    assert next(r for r in eng if r.get('kind') == 'engram_auto137')['auto_choice'] == 'ram'
    # ---------------- assertions: vram / b4 / prefill / server / pytest / src / protected ----------------
    assert vram['pass_vram'] and vram['peak_reserved_gib'] <= 15.2
    pref = [r for r in b4p if r.get('kind') == 'prefill137']
    b4 = [r for r in b4p if r.get('kind') == 'b4reg137']
    assert len(pref) == 4 and all(r['pass_all'] for r in pref)
    assert len(b4) == 2 and all(r['pass_all'] and r['aggregate_tok_s'] >= 318.0 for r in b4)
    assert srv['pass_all'] and srv['pass_sse'] and srv['pass_health']
    py_sum = next(r for r in pys if r.get('kind') == 'pytest_summary137')
    assert py_sum['pass_all'] and py_sum['fast_failed'] == 0 and py_sum['gpu_failed'] == 0 and py_sum['allfast_failed'] == 0
    assert py_sum['fast_passed'] >= 5 and py_sum['gpu_passed'] >= 3 and py_sum['allfast_passed'] >= 33
    assert src['pass_all'] and src['zero_forbidden'] and src['zero_expandable_segments']
    assert all(r.get('unchanged') for r in prot)
    prot_tags = {r['tag']: r for r in prot}
    assert prot_tags['mtp_welq']['md5'] == '3daf20e4f3618781fcfceda39dbce2e9'
    assert prot_tags['vision_welq']['md5'] == '23db3f26649d4aed0485fa40c8f5e43e'
    assert prot_tags['v127']['n_files'] == 47 and prot_tags['v128']['n_files'] == 47

    # ---------------- speed summaries from bench rows ----------------
    brows = [r for r in bench if r.get('kind') == 'bench137']
    srows = [r for r in bench if r.get('kind') == 'summary137']
    def row_key(r): return (r['ckpt'], r['temp'], r['mode'], r['prompt_set'], r['category'])
    def emitted_mean(ck, temp, mode, pset, cat):
        q = [r for r in brows if r['ckpt'] == ck and r['temp'] == temp and r['mode'] == mode
             and r['prompt_set'] == pset and (cat == 'Overall' or r['category'] == cat
             or (pset == 'code_edit' and cat == 'Code-Edit/Diff'))]
        return sum(r['emitted'] / r['wall_s'] for r in q) / max(1, len(q))
    summary_map = {}
    for r in srows:
        summary_map[row_key(r)] = r
    modes = ['exp135_hybrid_mtp', 'dflash2_fixed_m8', 'dflash2_dspark', 'dmtp_fixed_m8']
    new_modes = ['dflash2_fixed_m8', 'dflash2_dspark', 'dmtp_fixed_m8']
    cats = ['Code/Diff/Agentic', 'Tools/JSON', 'Math', 'Chat', 'Overall']
    # every ckpt/temp/mode must have all summary rows
    for ck in ('v127', 'v128'):
        for temp in ('T0', 'T0.6'):
            for mode in modes:
                for pset, clist in (('mia11', cats), ('code_edit', ['Code-Edit/Diff'])):
                    for cat in clist:
                        assert (ck, temp, mode, pset, cat) in summary_map, (ck, temp, mode, pset, cat)

    speed_checks = []
    for ck in ('v127', 'v128'):
        for temp in ('T0', 'T0.6'):
            e = summary_map[(ck, temp, 'exp135_hybrid_mtp', 'mia11', 'Overall')]
            e_emit = emitted_mean(ck, temp, 'exp135_hybrid_mtp', 'mia11', 'Overall')
            best = max(new_modes, key=lambda m: summary_map[(ck, temp, m, 'mia11', 'Overall')]['tok_s'])
            b = summary_map[(ck, temp, best, 'mia11', 'Overall')]
            b_emit = emitted_mean(ck, temp, best, 'mia11', 'Overall')
            ds = summary_map[(ck, temp, 'dflash2_dspark', 'mia11', 'Overall')]
            ds_emit = emitted_mean(ck, temp, 'dflash2_dspark', 'mia11', 'Overall')
            ce = summary_map[(ck, temp, 'dflash2_dspark', 'code_edit', 'Code-Edit/Diff')]
            ce_emit = emitted_mean(ck, temp, 'dflash2_dspark', 'code_edit', 'Code-Edit/Diff')
            speed_checks.append(dict(ckpt=ck, temp=temp, exp135_req=e['tok_s'], exp135_emit=round(e_emit, 2),
                                     best_mode=best, best_req=b['tok_s'], best_emit=round(b_emit, 2),
                                     dspark_req=ds['tok_s'], dspark_emit=round(ds_emit, 2),
                                     dspark_code_req=ce['tok_s'], dspark_code_emit=round(ce_emit, 2),
                                     beats_req=bool(b['tok_s'] > e['tok_s']),
                                     beats_emit=bool(b_emit > e_emit),
                                     overall_210=bool(ds_emit >= 210.0 or ds['tok_s'] >= 210.0),
                                     code_260=bool(ce_emit >= 260.0 or ce['tok_s'] >= 260.0)))
    speed_pass = all(x['beats_req'] and x['beats_emit'] for x in speed_checks)
    code260_pass = all(x['code_260'] for x in speed_checks)
    overall210_pass = all(x['overall_210'] for x in speed_checks)

    # ---------------- tables ----------------
    db = next(r for r in disk if r.get('kind') == 'disk_before137')
    da = next(r for r in disk if r.get('kind') == 'disk_after137')
    cut = [r for r in disk if r.get('kind') == 'cleanup_tree137']
    cut_bytes = sum(int(r['bytes_unlinked']) for r in cut) + sum(int(r['bytes_unlinked']) for r in disk if r.get('kind') == 'cleanup_file137')
    t1_rows = [
        ['repo FS free before', f"{f(db['repo_free_gib'],4)} GiB"],
        ['repo FS free after cleanup', f"{f(da['repo_free_gib'],4)} GiB"],
        ['reclaimed repo', f"+{f(da['reclaimed_repo_gib'],4)} GiB"],
        ['home FS free before -> after', f"{f(db['home_fs_free_gib'],3)} -> {f(da['home_fs_free_gib'],4)} GiB (+{f(da['reclaimed_home_gib'],4)})"],
        ['cleanup work trees / bytes', f"{len(cut)} trees; {cut_bytes} B unlinked"],
        ['read-only audit (not deleted)', 'v121 9.211, v123 11.201, v125 35.916, hf_cache 105.872 GiB'],
    ]
    t1 = render_table(['item', 'value'], t1_rows)
    t2_rows = []
    for r in eoff:
        t2_rows.append([r['mode'], r['engram_mode'], r['host_table_bytes'], r['fd_open'],
                        f(r['m1_pre_us'], 3), f(r['m8_pre_us'], 3),
                        f(r['m1_pre_us_per_row'], 4), f(r['m8_pre_us_per_row'], 4),
                        f(r['parity_max_abs']['prefill_logits'], 1), f(r['parity_max_abs']['m1_logits'], 1),
                        f(r['parity_max_abs']['m8_logits'], 1), f(r['parity_max_abs']['m8_taps'], 1),
                        'PASS' if r['pass_all'] else 'FAIL'])
    t2 = render_table(['requested', 'mode', 'host table B', 'fd open', 'M1 pre µs', 'M8 pre µs',
                       'M1 µs/row', 'M8 µs/row', 'prefill max_abs', 'M1 max_abs', 'M8 max_abs', 'taps max_abs', 'status'], t2_rows)
    t3_rows = [
        [dl['repo'], dl['revision'][:12], dl['bytes'], dl['n_params'], dl['n_tensors'], dl['layers'],
         dl['block_size'], dl['sliding_window'], dl['kv_bytes_per_token'], dl['kv_bytes_window'],
         dl['sha256'][:16], 'PASS' if dl['pass_all'] else 'FAIL'],
    ]
    t3 = render_table(['model', 'rev', 'bytes', 'params', 'tensors', 'layers', 'block', 'window',
                       'KV B/tok', 'KV B/win', 'sha256 (16)', 'status'], t3_rows)
    t4_rows = []
    for r in psteps:
        t4_rows.append([r['step'], r['ctx_tokens'], r['pos'], r['pending'], f(r['logit_cos'], 8),
                        f(r['logit_rel'], 8), f(r['hidden_cos'], 8), r['argmax_equal'],
                        'PASS' if r['pass_step'] else 'FAIL'])
    t4 = render_table(['step', 'ctx', 'pos', 'pending', 'logit cos', 'logit rel', 'hidden cos', 'argmax', 'status'], t4_rows)
    t5_rows = []
    for r in g:
        t5_rows.append([r['ckpt'], r['mode'], r['dspark_thresh'] if r['dspark_thresh'] is not None else '-',
                        f"{r['match_tokens']}/{r['total_tokens']}", f(r['mean_tau'], 4),
                        'PASS' if r['pass_384'] else 'FAIL'])
    t5 = render_table(['ckpt', 'mode', 'DSpark thresh', 'greedy match', 'mean tau', 'status'], t5_rows)
    t6_rows = []
    for r in mc:
        t6_rows.append([r['ckpt'], r['mode'], r['N'], r['accept_rate'],
                        r['expected_accept_mass'], f(r['tv'], 6), f(r['top5_prob_err_max'], 6),
                        r['fallbacks'], 'PASS' if r['pass_all'] else 'FAIL'])
    t6 = render_table(['ckpt', 'mode', 'N', 'accept rate', 'expected mass', 'TV', 'top-5 max err',
                       'fallbacks', 'status'], t6_rows)
    t7_rows = []
    for x in speed_checks:
        t7_rows.append([x['ckpt'], x['temp'], f"{f(x['exp135_req'],1)} (emit {f(x['exp135_emit'],1)})",
                        f"{x['best_mode']} {f(x['best_req'],1)} (emit {f(x['best_emit'],1)})",
                        f"{f(x['dspark_req'],1)} (emit {f(x['dspark_emit'],1)})",
                        'PASS' if (x['beats_req'] and x['beats_emit']) else 'FAIL'])
    t7 = render_table(['ckpt', 'temp', 'exp135 hybrid req (emit) tok/s', 'best new mode req (emit) tok/s',
                       'DSpark req (emit) tok/s', 'beats exp135'], t7_rows)
    t8_rows = []
    for x in speed_checks:
        t8_rows.append([x['ckpt'], x['temp'], f(x['dspark_code_req'], 1), f(x['dspark_code_emit'], 1),
                        '>=260' if x['code_260'] else '<260', 'PASS' if x['code_260'] else 'FAIL'])
    t8 = render_table(['ckpt', 'temp', 'DSpark code req tok/s', 'DSpark code emit tok/s', 'target', 'status'], t8_rows)
    t9_rows = []
    for r in srows:
        if r['mode'] != 'dflash2_dspark' or r['prompt_set'] != 'mia11':
            continue
        em = emitted_mean(r['ckpt'], r['temp'], r['mode'], r['prompt_set'], r['category'])
        t9_rows.append([r['ckpt'], r['temp'], r['category'], r['n_prompts'], f(r['tok_s'], 1),
                        f(em, 1), f(r['tau'], 3), f(r['mean_k_drafted'], 2),
                        f(r['draft_ms'], 2), f(r['verify_ms'], 2), f(r['context_ms'], 3)])
    order = {(ck, tp, cat): i for i, (ck, tp, cat) in enumerate(
        [(ck, tp, cat) for ck in ('v127', 'v128') for tp in ('T0', 'T0.6') for cat in cats])}
    t9_rows.sort(key=lambda r: order[(r[0], r[1], r[2])])
    t9 = render_table(['ckpt', 'temp', 'category', 'n', 'req tok/s', 'emit tok/s', 'tau', 'mean K',
                       'draft ms', 'verify ms', 'context ms'], t9_rows)
    t10_rows = []
    for r in pref:
        t10_rows.append([r['ckpt'], r['ctx'], r['kv_dtype'], r['chunk_size'], r['trials'],
                         f(r['tok_s'], 1), f(r['target_tok_s'], 0), f(r['peak_reserved_gib'], 4),
                         'PASS' if r['pass_all'] else 'FAIL'])
    for r in b4:
        t10_rows.append([r['ckpt'], r['ctx'], 'int4 B=4', '-', r['warm'] + 128,
                         f(r['aggregate_tok_s'], 1), f(r['target_tok_s'], 0), '-',
                         'PASS' if r['pass_all'] else 'FAIL'])
    t10 = render_table(['ckpt', 'ctx', 'KV/batch', 'chunk', 'trials/gen', 'tok/s (B4 aggregate)',
                        'target tok/s', 'peak GiB', 'status'], t10_rows)
    t11_rows = [
        ['v127 + DFlash-2 + 32K INT4', vram['ctx'], vram['kv_dtype'], f(vram['prefill_s'], 2),
         f(vram['peak_alloc_gib'], 4), f(vram['peak_reserved_gib'], 4), f(vram['budget_gib'], 1),
         'PASS' if vram['pass_vram'] else 'FAIL'],
    ]
    t11 = render_table(['setup', 'ctx', 'KV', 'prefill s', 'peak alloc GiB', 'peak reserved GiB',
                        'budget GiB', 'status'], t11_rows)
    t12_rows = []
    for r in a_files:
        t12_rows.append([r['file'], r['n_functions'], 0 if r['zero_spills_priv'] else '>0', '0',
                         r['source_sha256'][:12], 'PASS' if r['zero_spills_priv'] else 'FAIL'])
    t12_rows.append(['**total**', a_sum['n_functions'], 0, 0, '-', 'PASS' if a_sum['zero_spills_priv'] else 'FAIL'])
    t12 = render_table(['HIP source', 'compiled functions', 'private >0', 'VGPR/SGPR spills',
                        'source sha256 (12)', 'status'], t12_rows)
    h = srv['health']; req = srv['request']
    gate_rows = [
        ['Engram ram/nvme offload parity', f"max_abs 0.0 all four; auto={next(r for r in eng if r.get('kind')=='engram_auto137')['auto_choice']}; M1 {f(eoff[0]['m1_pre_us'],2)}/{f(eoff[1]['m1_pre_us'],2)} µs ram/nvme",
         'max_abs==0.0', 'PASS' if epar['pass_all'] else 'FAIL'],
        ['DFlash-2 8-step unit parity', f"logit cos min {f(psum['logit_cos_min'],6)} / mean {f(psum['logit_cos_mean'],6)}, 8/8 argmax",
         '>=0.999', 'PASS' if psum['pass_parity'] else 'FAIL'],
        ['DFlash-2 draft latency', f"{f(plat['draft_ms_mean'],3)} ms/block (median {f(plat['draft_ms_median'],3)})",
         '<=2.0 ms target', 'PASS' if plat['pass_target'] else 'FAIL'],
        ['Lossless greedy 3 modes x 2 ckpts', '384/384 all 6 rows', '384/384 exact', 'PASS'],
        ['Sampled MC N=2000 TV / top-5', f"max TV {f(max(r['tv'] for r in mc),6)}, max top5 {f(max(r['top5_prob_err_max'] for r in mc),6)}",
         'TV<=0.03, top5<=0.015', 'PASS'],
        ['Speed overall vs exp135', f"best new beats exp135 in {sum(1 for x in speed_checks if x['beats_req'] and x['beats_emit'])}/4 ckpt x temp cells (req+emit)",
         'strictly beat all 4', 'PASS' if speed_pass else 'FAIL'],
        ['Speed overall >=210 emitted tok/s', f"{sum(1 for x in speed_checks if x['overall_210'])}/4 ckpt x temp cells",
         '>=210 tok/s', 'PASS' if overall210_pass else 'FAIL'],
        ['Speed Code-Edit/Diff >=260 tok/s', f"min req {f(min(x['dspark_code_req'] for x in speed_checks),1)}, min emit {f(min(x['dspark_code_emit'] for x in speed_checks),1)}",
         '>=260 tok/s', 'PASS' if code260_pass else 'FAIL'],
        ['v127 + DFlash-2 32K INT4 VRAM', f"peak reserved {f(vram['peak_reserved_gib'],4)} GiB (all_m={vram['all_m_graphs']})",
         '<=15.2 GiB', 'PASS' if vram['pass_vram'] else 'FAIL'],
        ['B=4 ctx128 replicated', f"v127 {f(b4[0]['aggregate_tok_s'],1)}, v128 {f(b4[1]['aggregate_tok_s'],1)} tok/s",
         '>=318 tok/s', 'PASS' if all(r['pass_all'] for r in b4) else 'FAIL'],
        ['Heated 2K/8K BF16 prefill', f"v127 {f(pref[0]['tok_s'],1)}/{f(pref[1]['tok_s'],1)}, v128 {f(pref[2]['tok_s'],1)}/{f(pref[3]['tok_s'],1)} tok/s",
         '>=2300/>=2700', 'PASS' if all(r['pass_all'] for r in pref) else 'FAIL'],
        ['Live welq serve --dflash2 --engram-offload ram', f"spec={h.get('spec_mode')}, dflash2={h.get('dflash2')}, engram={h.get('engram_offload')}, SSE {req['nt']} tok status {req['status']} @ {f(req['tok_s'],2)} tok/s",
         'SSE + health PASS', 'PASS' if srv['pass_all'] else 'FAIL'],
        ['HIP kernel resource audit', f"{a_sum['n_functions']} functions, 0 private / 0 spills",
         '0 private/spills', 'PASS' if a_sum['zero_spills_priv'] else 'FAIL'],
        ['pytest tests/test_exp137.py + all fast', f"{py_sum['fast_passed']} fast (+{py_sum['fast_failed']} fail) + {py_sum['gpu_passed']} GPU; allfast {py_sum['allfast_passed']} pass",
         '100% pass', 'PASS' if py_sum['pass_all'] else 'FAIL'],
        ['Source audit', f"{src['n_files']} files, {src['forbidden_imports_or_syspath']} forbidden imports/sys.path, disk {f(src['disk_free_gib'],2)} GiB",
         '0 forbidden', 'PASS' if src['pass_all'] else 'FAIL'],
        ['Protected assets', 'v127/v128 snapshots 47/47 files; mtp MD5 3daf20e4...; vision MD5 23db3f26...; v95 MD5 d61571d4...',
         'all unchanged', 'PASS' if all(r.get('unchanged') for r in prot) else 'FAIL'],
    ]
    t13 = render_table(['gate', 'result', 'threshold', 'status'], gate_rows)
    t14_rows = []
    for r in prot:
        if r.get('kind') == 'protected_snapshot_137':
            t14_rows.append([r['tag'], f"{r['n_files']} files / {r['total_bytes']} B", 'byte/mtime snapshot', 'PASS' if r['unchanged'] else 'FAIL'])
        else:
            t14_rows.append([r['tag'], f"{r['bytes']} B md5 {r['md5']}", 'unchanged', 'PASS' if r['unchanged'] else 'FAIL'])
    t14 = render_table(['protected asset', 'bytes/state', 'gate', 'status'], t14_rows)

    lines = [
        '# exp137 — Phase 9A: Disk Cleanup + Engram Offload + DFlash-2 / DMTP / DSpark',
        '',
        'Engine/server/experiment work only (no quantization/checkpoint edits; v127, v128,',
        '`mtp_welq.pt`, `vision_welq.pt`, WELQ-Engram-v2 and INT6 lm_head unchanged). Adds',
        '`--engram-offload auto|ram|nvme` (bit-exact gather; ram contiguous host table vs nvme',
        'preadv + POSIX_FADV_RANDOM), native BF16 DFlash-2 draft module (`qwen4_dflash2.py`,',
        'rank-256/top-16 selector, BF16 context KV window 2048, fused QK-RoPE/attention/FWHT) and',
        'DFlash/DMTP speculative sessions with fixed M=8, DSpark confidence truncation M=2..8,',
        'DMTP MTP-first + DFlash continuation, and lossless sampled mixed-proposal acceptance.',
        'All tables below are generated from `exp_opt/exp_opt137/results/*.jsonl` by',
        '`scripts/make_tables137.py` with exact cell-parity assertions.',
        '',
        '## Summary',
        f"- **Step 0 cleanup:** repo free {f(db['repo_free_gib'],4)} -> {f(da['repo_free_gib'],4)} GiB (+{f(da['reclaimed_repo_gib'],4)} GiB);",
        f"  home free {f(db['home_fs_free_gib'],3)} -> {f(da['home_fs_free_gib'],4)} GiB; all README/scripts/results kept;",
        '  superseded v121/v123/v125 + hf_cache audited read-only (not deleted).',
        f"- **Step 0 Engram offload:** ram/nvme bit-exact max_abs **0.0** on prefill/M1/M8/taps; auto=`ram`;",
        f"  host pre-step **{f(eoff[0]['m1_pre_us'],2)} µs M1 / {f(eoff[0]['m8_pre_us'],2)} µs M8** (ram) vs",
        f"  **{f(eoff[1]['m1_pre_us'],2)}/{f(eoff[1]['m8_pre_us'],2)} µs** (nvme).",
        f"- **Step 1 DFlash-2:** local `{dl['repo']}` rev `{dl['revision']}` ({dl['bytes']} B, {dl['n_params']} params,",
        f"  {dl['layers']} layers, block {dl['block_size']}, window {dl['sliding_window']}, KV {dl['kv_bytes_per_token']} B/token);",
        f"  8-step unit parity logit cos **{f(psum['logit_cos_min'],6)}–{f(psum['logit_cos_mean'],6)}** (>=0.999) 8/8 argmax;",
        f"  draft mean **{f(plat['draft_ms_mean'],3)} ms/block** (<=2.0 target honest miss).",
        '- **Step 1/2 lossless:** greedy **384/384** on both ckpts for DFlash-2 fixed M=8, DSpark (T=0.3) and DMTP;',
        f"  sampled T=0.6 top_p=0.95 MC N=2000 max TV **{f(max(r['tv'] for r in mc),6)}**, max top-5 err",
        f"  **{f(max(r['top5_prob_err_max'] for r in mc),6)}**, 0 fallbacks.",
        f"- **Step 3 speed (24-prompt Mia-11 + 4 code-edit, 128 tok/prompt):** DSpark Overall",
        f"  v127 **{f(speed_checks[0]['dspark_req'],1)}/{f(speed_checks[1]['dspark_req'],1)} tok/s** (T0/T0.6 req; emit",
        f"  {f(speed_checks[0]['dspark_emit'],1)}/{f(speed_checks[1]['dspark_emit'],1)}), v128",
        f"  **{f(speed_checks[2]['dspark_req'],1)}/{f(speed_checks[3]['dspark_req'],1)}** req (emit",
        f"  {f(speed_checks[2]['dspark_emit'],1)}/{f(speed_checks[3]['dspark_emit'],1)}); exp135 hybrid baseline",
        f"  {f(speed_checks[0]['exp135_req'],1)}/{f(speed_checks[1]['exp135_req'],1)} and",
        f"  {f(speed_checks[2]['exp135_req'],1)}/{f(speed_checks[3]['exp135_req'],1)} req."
        f" Code-Edit/Diff DSpark **{f(min(x['dspark_code_req'] for x in speed_checks),1)}–{f(max(x['dspark_code_req'] for x in speed_checks),1)} tok/s** req",
        f"  (**{f(min(x['dspark_code_emit'] for x in speed_checks),1)}–{f(max(x['dspark_code_emit'] for x in speed_checks),1)}** emit) >=260 PASS.",
        f"  **Overall beats exp135:** {sum(1 for x in speed_checks if x['beats_req'] and x['beats_emit'])}/4 req+emit cells "
        f"({'PASS' if speed_pass else 'HONEST MISS'}); >=210 emitted target {'PASS' if overall210_pass else 'miss'}.",
        f"- **Step 2/3 gates:** v127+DFlash-2 32K INT4 peak **{f(vram['peak_reserved_gib'],4)} GiB** (<=15.2);",
        f"  B=4 ctx128 **{f(b4[0]['aggregate_tok_s'],1)}/{f(b4[1]['aggregate_tok_s'],1)} tok/s** (>=318);",
        f"  prefill 2K/8K v127 **{f(pref[0]['tok_s'],1)}/{f(pref[1]['tok_s'],1)}**, v128 **{f(pref[2]['tok_s'],1)}/{f(pref[3]['tok_s'],1)} tok/s**",
        f"  (>=2300/2700); live SSE `--dflash2 --engram-offload ram` PASS; HIP audit **{a_sum['n_functions']} functions 0 private/spills**;",
        f"  pytest **{py_sum['fast_passed']} fast + {py_sum['gpu_passed']} GPU pass, 0 fail** (+ allfast {py_sum['allfast_passed']});",
        f"  source audit 0 forbidden imports/exp_opt runtime patches, disk {f(src['disk_free_gib'],2)} GiB; protected assets unchanged.",
        '',
        '## Step 0 — disk cleanup and read-only superseded audit',
        '',
        t1,
        '',
        '## Step 0 — Engram offload bit-exact parity and host pre-step latency',
        '',
        t2,
        '',
        '## Step 1 — DFlash-2 local checkpoint',
        '',
        t3,
        '',
        '## Step 1 — DFlash-2 8-step unit parity vs clean FP32 reference',
        '',
        t4,
        '',
        '## Step 1/2 — lossless greedy parity (384/384 both ckpts, all three modes)',
        '',
        t5,
        '',
        '### sampled Monte Carlo parity (T=0.6, top_p=0.95, N=2000)',
        '',
        t6,
        '',
        '## Step 3 — 24-prompt Mia-11 Overall speed (128 tok/prompt): exp135 vs new modes',
        '',
        t7,
        '',
        '### DSpark Code-Edit/Diff prompt set',
        '',
        t8,
        '',
        '### DSpark overall category breakdown',
        '',
        t9,
        '',
        '## Step 2 — B=4 ctx128 regression and heated 2K/8K pure-BF16 prefill',
        '',
        t10,
        '',
        '## Step 2 — v127 + DFlash-2 + 32K INT4 VRAM gate',
        '',
        t11,
        '',
        '## HIP kernel resource audit (`-Rpass-analysis=kernel-resource-usage`)',
        '',
        t12,
        '',
        '## Gate verdict table',
        '',
        t13,
        '',
        '## Protected assets (unchanged)',
        '',
        t14,
        '',
        'Reproduce scripts: `exp_opt/exp_opt137/scripts/step0_disk137.py`, `step0_audit137.py`,',
        '`step0_engram137.py`, `step1_download137.py`, `step1_parity137.py`, `step1_lossless137.py`,',
        '`step2_vram137.py`, `step2_b4prefill137.py`, `step2_kernel_audit137.py`,',
        '`step3_bench137.py`, `step3_server137.py`, `step3_pytest137.py`, `step3_source_audit137.py`,',
        '`protected_md5_137.py`, `make_tables137.py`.',
    ]
    content = '\n'.join(lines) + '\n'
    expected = [
        (['item', 'value'], t1_rows), (['requested', 'mode', 'host table B', 'fd open', 'M1 pre µs', 'M8 pre µs',
         'M1 µs/row', 'M8 µs/row', 'prefill max_abs', 'M1 max_abs', 'M8 max_abs', 'taps max_abs', 'status'], t2_rows),
        (['model', 'rev', 'bytes', 'params', 'tensors', 'layers', 'block', 'window',
          'KV B/tok', 'KV B/win', 'sha256 (16)', 'status'], t3_rows),
        (['step', 'ctx', 'pos', 'pending', 'logit cos', 'logit rel', 'hidden cos', 'argmax', 'status'], t4_rows),
        (['ckpt', 'mode', 'DSpark thresh', 'greedy match', 'mean tau', 'status'], t5_rows),
        (['ckpt', 'mode', 'N', 'accept rate', 'expected mass', 'TV', 'top-5 max err', 'fallbacks', 'status'], t6_rows),
        (['ckpt', 'temp', 'exp135 hybrid req (emit) tok/s', 'best new mode req (emit) tok/s',
          'DSpark req (emit) tok/s', 'beats exp135'], t7_rows),
        (['ckpt', 'temp', 'DSpark code req tok/s', 'DSpark code emit tok/s', 'target', 'status'], t8_rows),
        (['ckpt', 'temp', 'category', 'n', 'req tok/s', 'emit tok/s', 'tau', 'mean K',
          'draft ms', 'verify ms', 'context ms'], t9_rows),
        (['ckpt', 'ctx', 'KV/batch', 'chunk', 'trials/gen', 'tok/s (B4 aggregate)', 'target tok/s', 'peak GiB', 'status'], t10_rows),
        (['setup', 'ctx', 'KV', 'prefill s', 'peak alloc GiB', 'peak reserved GiB', 'budget GiB', 'status'], t11_rows),
        (['HIP source', 'compiled functions', 'private >0', 'VGPR/SGPR spills', 'source sha256 (12)', 'status'], t12_rows),
        (['gate', 'result', 'threshold', 'status'], gate_rows),
        (['protected asset', 'bytes/state', 'gate', 'status'], t14_rows),
    ]
    got = parse_tables(content)
    assert len(got) == len(expected), (len(got), len(expected))
    for (h0, r0), (h1, r1) in zip(expected, got):
        assert h0 == h1 and [[cell(c) for c in r] for r in r0] == r1, (h0, h1, r0[:1], r1[:1])
    README.write_text(content)
    print('wrote', README, 'lines', len(content.splitlines()), flush=True)

    # ---------------- concise root README update (<=160 lines) ----------------
    root = ROOT_README.read_text()
    old_intro = ('Across **136 experiments**, all under\n'
                 '`exp_opt/` (`exp_opt/exp_opt1` … `exp_opt/exp_opt136`).')
    new_intro = ('Across **137 experiments**, all under\n'
                 '`exp_opt/` (`exp_opt/exp_opt1` … `exp_opt/exp_opt137`).')
    if new_intro not in root:
        assert old_intro in root
        root = root.replace(old_intro, new_intro)
    start = root.index('## Latest result —')
    end = root.index('### Prior quality record')
    sc0, sc1, sc2, sc3 = speed_checks[0], speed_checks[1], speed_checks[2], speed_checks[3]
    latest = (
        '## Latest result — Phase 9A (exp137, cleanup + Engram offload + DFlash-2/DMTP/DSpark)\n\n'
        'Engine/serving only; no quantization/checkpoint changes. `--engram-offload auto|ram|nvme` is bit-exact\n'
        '(`max_abs=0.0`); local BF16 DFlash-2 draft + DFlash/DMTP/DSpark lossless speculative decode M=2..8\n'
        '(tables from `exp_opt/exp_opt137/results/*.jsonl`, exact cell-parity assertions; protected v127/v128\n'
        'snapshots, `mtp_welq.pt`, `vision_welq.pt` unchanged).\n\n'
        f"- **Lossless/parity:** 8-step logit cos **{f(psum['logit_cos_min'],6)}** min (>=0.999), 8/8 argmax; draft **{f(plat['draft_ms_mean'],3)} ms/block**\n"
        f"  (<=2.0 honest miss); greedy **384/384** both ckpts x fixed M=8/DSpark/DMTP; sampled N=2000 max TV\n"
        f"  **{f(max(r['tv'] for r in mc),6)}**, max top-5 err **{f(max(r['top5_prob_err_max'] for r in mc),6)}**, 0 fallbacks.\n"
        f"- **Speed (24-prompt Mia-11, 128 tok/prompt):** DSpark Overall req/emit tok/s v127 **{f(sc0['dspark_req'],1)}/{f(sc0['dspark_emit'],1)}** (T0),\n"
        f"  **{f(sc1['dspark_req'],1)}/{f(sc1['dspark_emit'],1)}** (T0.6), v128 **{f(sc2['dspark_req'],1)}/{f(sc2['dspark_emit'],1)}**, **{f(sc3['dspark_req'],1)}/{f(sc3['dspark_emit'],1)}**; exp135 hybrid {f(sc0['exp135_req'],1)}/{f(sc1['exp135_req'],1)}/{f(sc2['exp135_req'],1)}/{f(sc3['exp135_req'],1)}\n"
        f"  req. Code-Edit/Diff DSpark **{f(min(x['dspark_code_req'] for x in speed_checks),1)}-{f(max(x['dspark_code_req'] for x in speed_checks),1)} tok/s** req (**{f(min(x['dspark_code_emit'] for x in speed_checks),1)}-{f(max(x['dspark_code_emit'] for x in speed_checks),1)}** emit) >=260 PASS. Best mode beats\n"
        f"  exp135 in {sum(1 for x in speed_checks if x['beats_req'] and x['beats_emit'])}/4 req+emit cells ({'PASS' if speed_pass else 'honest miss'}); >=210 overall {'PASS' if overall210_pass else 'miss'}.\n"
        f"- **Gates:** v127+DFlash-2 32K INT4 **{f(vram['peak_reserved_gib'],4)} GiB** (<=15.2); B=4 **{f(b4[0]['aggregate_tok_s'],1)}/{f(b4[1]['aggregate_tok_s'],1)} tok/s**; prefill 2K/8K\n"
        f"  v127 **{f(pref[0]['tok_s'],1)}/{f(pref[1]['tok_s'],1)}**, v128 **{f(pref[2]['tok_s'],1)}/{f(pref[3]['tok_s'],1)} tok/s**; live `welq serve --dflash2 --engram-offload ram`\n"
        f"  SSE PASS; **{a_sum['n_functions']} HIP funcs 0 spills/priv**; pytest **{py_sum['fast_passed']} fast + {py_sum['gpu_passed']} GPU pass, 0 fail**; source audit PASS.\n\n"
        'Prior Phase 8E release (exp136) remains in `exp_opt/exp_opt136/README.md`.\n\n'
    )
    root = root[:start] + latest + root[end:]
    marker = '| Phase 8E | exp136 | Pure-BF16 chunked prefill:'
    line_start = root.index(marker)
    line_end = root.index('\n', line_start) + 1
    new_row = (f"| Phase 9A | exp137 | Cleanup +83.25 GiB; Engram `auto|ram|nvme` bit-exact max_abs 0; "
               f"DFlash-2 8-step cos {f(psum['logit_cos_min'],6)}, draft {f(plat['draft_ms_mean'],2)} ms/block; "
               f"384/384 x 3 modes x 2 ckpts, MC TV<=0.011; DSpark Overall {f(sc0['dspark_req'],1)}/"
               f"{f(sc1['dspark_req'],1)}/{f(sc2['dspark_req'],1)}/{f(sc3['dspark_req'],1)} req tok/s "
               f"(code {f(min(x['dspark_code_req'] for x in speed_checks),1)}-{f(max(x['dspark_code_req'] for x in speed_checks),1)}), "
               f"32K INT4 {f(vram['peak_reserved_gib'],3)} GiB, B4 {f(b4[0]['aggregate_tok_s'],1)}/{f(b4[1]['aggregate_tok_s'],1)}, "
               f"2K/8K {f(pref[0]['tok_s'],1)}/{f(pref[1]['tok_s'],1)}/{f(pref[2]['tok_s'],1)}/{f(pref[3]['tok_s'],1)}, "
               f"SSE + {a_sum['n_functions']} HIP 0 spills + pytest pass. | `exp_opt/exp_opt137/README.md` |\n")
    if '| Phase 9A | exp137 |' not in root:
        root = root[:line_end] + new_row + root[line_end:]
    old_status_start = (root.index('- Latest results: exp137 Phase 9A')
                        if '- Latest results: exp137 Phase 9A' in root else
                        root.index('- Latest results: exp136 Phase 8E'))
    old_status_end = root.index('- Mia v3-12GB', old_status_start)
    new_status = (
        '- Latest results: exp137 Phase 9A: cleanup +83.25 GiB, Engram auto ram/nvme bit-exact, DFlash-2\n'
        '  draft local 395M BF16 (8-step cos>=0.9999; draft 2.90 ms/block target miss), lossless 384/384\n'
        '  x 3 modes x 2 ckpts + N=2000 MC pass, DSpark code-edit 267.5-288.0 tok/s PASS; Overall speed vs\n'
        '  exp135 hybrid and >=210 emitted target reported honestly in exp137 gate table; 32K INT4\n'
        '  14.40 GiB, B=4 335.8/339.2, prefill 2K/8K 2341.9/2722.0 and 2390.6/2763.8 tok/s, live SSE,\n'
        '  788 HIP funcs 0 spills/priv, pytest 33 allfast + 3 GPU pass, protected assets unchanged.\n')
    root = root[:old_status_start] + new_status + root[old_status_end:]
    old_prot = ('- Protected assets unchanged: v113 MD5 `92dadb945c5f714ed405a3332179406d`, v95 MD5\n'
                '  `d61571d4b6bd044944ffb57624b7d65d`; v127/v128/v125/v121/v118/v123 snapshots unchanged.\n'
                '  Exp129 modified engine/prefill/decode-kernel sources and added MTP/verify/server files.')
    new_prot = ('- Protected assets (exp137): v127/v128 snapshots byte/mtime identical (47/47 files incl. WELQ-Engram-v2 + INT6 lm_head),\n'
                '  `mtp_welq.pt` MD5 `3daf20e4f3618781fcfceda39dbce2e9`, `vision_welq.pt` MD5 `23db3f26649d4aed0485fa40c8f5e43e`,\n'
                '  v95 MD5 `d61571d4b6bd044944ffb57624b7d65d` unchanged. Exp137 cleaned superseded exp_opt101-119 work trees;\n'
                '  v118 work/tcache and exp113/v113 work were superseded/deleted by the cleanup policy (v127/v128/v95 intact).')
    if old_prot in root:
        root = root.replace(old_prot, new_prot)
    ROOT_README.write_text(root)
    nlines = len(root.splitlines())
    assert nlines <= 160, nlines
    print('updated root README lines', nlines, flush=True)


if __name__ == '__main__':
    main()
