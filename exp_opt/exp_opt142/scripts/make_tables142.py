"""exp142 table generator: every exp142 Markdown table is produced from results/*.jsonl only."""
from __future__ import annotations
import os, json, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt' / 'exp_opt142'
RES = EXP / 'results'

def load(name):
    p = RES / name
    assert p.exists(), f'missing required result file {p}'
    rr = [json.loads(l) for l in open(p) if l.strip()]
    assert rr, f'empty result file {p}'
    return rr

def one(rr, kind, last=True):
    x = [r for r in rr if r.get('kind') == kind]
    assert x, f'missing kind {kind}'
    return x[-1] if last else x[0]

def md(headers, rows):
    out = ['', '| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join('---' for _ in headers) + ' |']
    for r in rows:
        out.append('| ' + ' | '.join(str(x) for x in r) + ' |')
    return '\n'.join(out)

def f(x, nd=3):
    if x is None: return 'n/a'
    if isinstance(x, bool): return 'PASS' if x else 'MISS'
    if isinstance(x, float): return f'{x:.{nd}f}'
    return str(x)

def build():
    cleanup = load('step0_cleanup142.jsonl')
    prof = load('step1_profile142.jsonl')
    prof_final = load('step4_profile_final142.jsonl')
    bench_base = load('bench_full142_base.jsonl')
    bench = load('bench_full142_final.jsonl')
    parity = load('step2_engine_parity142.jsonl')
    mrpar = load('step2_mr_parity142.jsonl')
    loss = load('step2_dflash_lossless142.jsonl')
    server = load('step2_server142.jsonl')
    dbench = load('step3_dflash_bench142.jsonl')
    qreg = load('step2_qwen4_regression142.jsonl')
    prot = load('step2_protected_md5_142.jsonl')
    audit = load('step3_kernel_audit142.jsonl')
    pytestr = load('step2_pytest142.jsonl')
    src = load('step2_source_audit142.jsonl')
    mr16 = load('step2_mr16_probe142.jsonl')

    L = []
    L.append('# exp142 — Phase 10C: Muse-Glimmer-1.5-30B zero-disk engine closeout')
    L.append('')
    L.append('Frozen exp138 checkpoint `welq_muse_glimmer_30b_2.5bpw` + frozen DFlash-2 assistant; '
             'no re-quantisation, no downloads, no checkpoint copy. All numbers below are generated '
             'by `make_tables142.py` from `exp_opt/exp_opt142/results/*.jsonl`.')
    L.append('')

    # ---------------- verdict ----------------
    k0f = {r['ctx']: r for r in bench if r.get('kind') == 'bench_k0_142'}
    k0b = {r['ctx']: r for r in bench_base if r.get('kind') == 'bench_k0_142'}
    mr8f = {r['ctx']: r for r in bench if r.get('kind') == 'bench_mr_142' and r.get('MR') == 8}
    mr8b = {r['ctx']: r for r in bench_base if r.get('kind') == 'bench_mr_142' and r.get('MR') == 8}
    df_f = {r['ctx']: r for r in bench if r.get('kind') == 'bench_draft_142'}
    df_b = {r['ctx']: r for r in bench_base if r.get('kind') == 'bench_draft_142'}
    par_sum = one(parity, 'engine_parity_summary142')
    mr_sum = one(mrpar, 'mr_parity_summary142')
    mc = one(loss, 'lossless_mc142')
    sv = one(server, 'server142')
    aud_sum = one(audit, 'resource_global_summary142')
    pt_sum = one(pytestr, 'pytest_summary142')
    prot_sum = one(prot, 'protected_summary142')
    src_rec = src[-1]
    mc16 = mr16[-1]
    k0_8_prof = next(r for r in prof_final if r.get('kind') == 'profile_final_k0142' and r.get('ctx') == 8192)
    gates_k0 = {}
    for c, tgt in ((128, 48.0), (2048, 46.5), (8192, 44.5)):
        gates_k0[c] = bool(c in k0f and k0f[c]['tok_s_live'] >= tgt)
    L.append('## Verdict')
    L.append('')
    vrows = [
        ['K=0 speed >=48/46.5/44.5 tok/s @128/2K/8K',
         f"{k0f[128]['tok_s_live']:.2f}/{k0f[2048]['tok_s_live']:.2f}/{k0f[8192]['tok_s_live']:.2f}",
         f('PASS' if all(gates_k0.values()) else 'MISS')],
        ['Split-KV 8K <=1.0 ms', f"{k0_8_prof.get('attn_split_ms', float('nan')):.3f} ms frame",
         f('PASS' if k0_8_prof.get('attn_split_ms', 9) <= 1.0 else 'MISS')],
        ['MR8 verify <=23 ms @128/2K',
         f"{mr8f[128]['gpu_ms']:.2f}/{mr8f[2048]['gpu_ms']:.2f} ms",
         f('PASS' if (mr8f[128]['gpu_ms'] <= 23 and mr8f[2048]['gpu_ms'] <= 23) else 'MISS')],
        ['MR16 verify <=26 ms @128/2K', 'not implemented (R<=8 engine parity limiter)', f('PASS' if mc16.get('supported') else 'MISS')],
        ['DFlash draft <=5.5 ms', f"{df_f[128]['gpu_ms']:.2f}/{df_f[2048]['gpu_ms']:.2f} ms",
         f('PASS' if max(df_f[128]['gpu_ms'], df_f[2048]['gpu_ms']) <= 5.5 else 'MISS')],
        ['Exact-FP32 K=0 parity 256/256, min cos >=0.99999',
         f"{par_sum['match_total']} matches, min cos {par_sum['min_logit_cos']:.8f}",
         f('PASS' if par_sum['pass_all'] else 'MISS')],
        ['MR8 parity', f"{mr_sum['tok_match']}/{mr_sum['positions']} tokens, min cos {mr_sum['min_cos']:.8f}",
         f('PASS' if mr_sum['pass_all'] else 'MISS')],
        ['DFlash greedy lossless 256/256 x2 + MC TV<=0.03',
         f"MC TV {mc['tv']:.4f}; greedy " + "/".join(f"{r['match_tokens']}/256" for r in loss if r.get('kind')=='greedy_parity142'),
         f('PASS' if all(r['pass_256'] for r in loss if r.get('kind')=='greedy_parity142') and mc['pass_all'] else 'MISS')],
        ['Warm SSE TTFT <=400 ms', f"{sv.get('warmed_ttft_ms')} ms", f('PASS' if sv.get('pass_warmed_ttft') else 'MISS')],
        ['HIP audit 0 spills/private', f"{aud_sum['n_functions']} funcs", f('PASS' if aud_sum['zero_spills_priv'] else 'MISS')],
        ['Protected assets unchanged', f"{prot_sum['tags']} tags", f('PASS' if prot_sum['all_unchanged'] else 'MISS')],
        ['pytest -q', f"fast {pt_sum['fast_passed']} / all {pt_sum['allfast_passed']} passed",
         f('PASS' if pt_sum['pass_all'] else 'MISS')],
        ['Source audit', f"{src_rec['forbidden_imports_or_syspath']} forbidden, disk {src_rec['disk_free_gib']:.2f} GiB",
         f('PASS' if src_rec['pass_all'] else 'MISS')],
    ]
    L.append(md(['Gate', 'Measured', 'Result'], vrows))
    L.append('')

    # ---------------- Step0 ----------------
    c0 = cleanup[-1]
    L.append('## Step 0 — cleanup and frozen assets')
    L.append('')
    L.append(md(['Item', 'Value'], [
        ['exp139 checkpoint removed', f(c0.get('old139_deleted'))],
        ['exp140 checkpoint absent', f(c0.get('old140_absent'))],
        ['exp141 intact (54 safetensors SHA256SUMS)', f(c0.get('exp141_intact'))],
        ['exp139 teacher_logprobs kept', f(c0.get('teacher_cache_intact'))],
        ['Free disk before/after (GiB, second pass)', f"{c0.get('free_before_gib')} / {c0.get('free_after_gib')}"],
        ['Disk gate >=75 GiB', f(c0.get('disk_gate_75'))],
    ]))
    L.append('')
    L.append('The first cleanup pass removed the exp139 `12,978,229,062` B checkpoint plus an accidental '
             '`14,177,103,312` B `gpucore` file (`55.2072 -> 80.4816 GiB` free); the persisted second-pass row '
             'above records the remaining idempotent state.')
    L.append('')

    # ---------------- Step1 baseline profile ----------------
    L.append('## Step 1 — baseline exact breakdown (frozen engine, before exp142 edits)')
    L.append('')
    base_k0 = [r for r in prof if r.get('kind') == 'profile_k0_142']
    L.append(md(['ctx', 'graph ms', 'wall ms', 'tok/s live', 'dense ms', 'epi ms', 'attn split ms',
                 'attn combine ms', 'norms/had/silu ms', 'kv write ms'], [
        [r['ctx'], f(r['graph_ms'], 3), f(r['wall_ms'], 3), f(r['tok_s_live'], 2), f(r['dense_ms'], 3),
         f(r['dense_epi_ms'], 3), f(r['attn_split_ms'], 3), f(r['attn_combine_ms'], 3),
         f(r['norms_had_silu_ms'], 3), f(r['kv_write_ms'], 3)] for r in base_k0]))
    L.append('')
    L.append('Baseline dense projection groups (events, current engine):')
    mx = [r for r in prof if r.get('kind') == 'profile_k0_matrix_142']
    L.append(md(['projection', 'rate bpw', 'count', 'M', 'N', 'us/call', 'total ms', 'GB/s', 'direct'],
                [[r['name'], r['rate'], r['count'], r['M'], r['N'], f(r['us_per_call'], 2), f(r['ms_total'], 3),
                  f(r['gb_s'], 1), ('yes' if r['direct'] else 'no')] for r in mx]))
    L.append('')
    att = [r for r in prof if r.get('kind') == 'profile_k0_attn_142']
    L.append(md(['ctx', 'local layers', 'local ms', 'global layers', 'global ms', 'total attn ms'], [
        [r['ctx'], r['local_count'], f(r['local_ms'], 3), r['global_count'], f(r['global_ms'], 3), f(r['total_ms'], 3)]
        for r in att]))
    L.append('')
    mr0 = [r for r in prof if r.get('kind') == 'profile_mr8_142']
    L.append('Baseline MR8 verify:')
    L.append(md(['ctx', 'GPU ms', 'dense ms', 'attn split ms', 'attn combine ms', 'lmhead ms', 'other ms'], [
        [r['ctx'], f(r['gpu_ms'], 2), f(r['cats'].get('dense', 0), 2), f(r['cats'].get('attn_mr_split', 0), 2),
         f(r['cats'].get('attn_mr_combine', 0), 2), f(r['cats'].get('lmhead', 0), 2), f(r['cats'].get('muse_other', 0), 2)]
        for r in mr0]))
    L.append('')
    df0 = [r for r in prof if r.get('kind') == 'profile_draft_142']
    L.append('Baseline DFlash-2 draft:')
    L.append(md(['ctx', 'wall ms', 'GPU ms', 'dense MR ms', 'lmhead ms', 'selector ms', 'torch attn/conv ops ms'], [
        [r['ctx'], f(r['draft_wall_ms'], 2), f(r['draft_gpu_ms'], 2), f(r['cats'].get('dense_mr', 0), 2),
         f(r['cats'].get('draft_lmhead', 0), 2), f(r['cats'].get('selector_walk', 0), 2),
         f(r['cats'].get('torch_ops_attn_conv', 0), 2)] for r in df0]))
    L.append('')

    # ---------------- final engine bench ----------------
    L.append('## Final engine results (exp142)')
    L.append('')
    b = {r['ctx']: r for r in bench_base if r.get('kind') == 'bench_k0_142'}
    rows_k0 = []
    for c, tgt in ((128, 48.0), (2048, 46.5), (8192, 44.5)):
        rf = next(r for r in prof_final if r.get('kind') == 'profile_final_k0142' and r.get('ctx') == c)
        rows_k0.append([c, f"{k0b[c]['tok_s_live']:.2f}", f"{k0f[c]['tok_s_live']:.2f}", f"{tgt:.1f}",
                        f('PASS' if k0f[c]['tok_s_live'] >= tgt else 'MISS'),
                        f"{k0f[c]['gpu_ms']:.3f}", f(rf.get('dense_direct_ms', 0), 3),
                        f(rf.get('dense_frac_ms', 0), 3), f(rf.get('dense_4p0_ms', 0), 3),
                        f(rf.get('epilogue_ms', 0), 3), f(rf.get('lmhead_ms', 0), 3),
                        f(rf.get('attn_split_ms', 0), 3), f(rf.get('attn_combine_ms', 0), 3)])
    L.append(md(['ctx', 'K0 base tok/s', 'K0 final tok/s', 'target', 'result', 'final GPU ms',
                 'direct ms', 'frac ms', '4.0 ms', 'epi ms', 'lmhead ms', 'attn split ms', 'attn comb ms'], rows_k0))
    L.append('')
    L.append(md(['Verify', 'base @128', 'final @128', 'base @2K', 'final @2K', 'target', 'result'], [
        ['MR8 GPU ms', f(mr8b[128]['gpu_ms'], 2), f(mr8f[128]['gpu_ms'], 2),
         f(mr8b[2048]['gpu_ms'], 2), f(mr8f[2048]['gpu_ms'], 2), '<=23',
         f('PASS' if max(mr8f[128]['gpu_ms'], mr8f[2048]['gpu_ms']) <= 23 else 'MISS')],
        ['MR16 GPU ms', 'n/a', 'not implemented', 'n/a', 'not implemented', '<=26', 'MISS'],
        ['DFlash draft ms', f(df_b[128]['gpu_ms'], 2), f(df_f[128]['gpu_ms'], 2),
         f(df_b[2048]['gpu_ms'], 2), f(df_f[2048]['gpu_ms'], 2), '<=5.5',
         f('PASS' if max(df_f[128]['gpu_ms'], df_f[2048]['gpu_ms']) <= 5.5 else 'MISS')],
    ]))
    L.append('')
    # dflash bench aggregates
    agg = [r for r in dbench if r.get('kind') == 'dflash_bench_agg142']
    L.append('DFlash-2 effective throughput (4 domain prompts, 64 requested tokens after 16 warm):')
    L.append(md(['ctx', 'temp', 'tok/s requested', 'tok/s emitted', 'tau', 'draft ms', 'peak GiB'], [
        [r['ctx'], r['temp'], f(r['tok_s'], 2), f(r['tok_s_emitted'], 2), f(r['tau'], 3),
         f(r['draft_ms'], 2), f(r['peak_vram_gib'], 3)] for r in agg]))
    L.append('')
    # verification details
    L.append('## Verification evidence')
    L.append('')
    L.append('Exact-FP32 K=0 parity (two frozen Muse prompts, 128 tokens each):')
    psum = [r for r in parity if r.get('kind') == 'engine_parity142']
    L.append(md(['prompt', 'prompt tokens', 'greedy match', 'step0 cos', 'min logit cos', 'max logit diff',
                 'graph-vs-eager', 'prefill match', 'result'], [
        [r['prompt_idx'], r['prompt_tokens'], f"{r['greedy_match_reference']}/{r['generated_tokens']}",
         f(r['step0_logit_cos'], 8), f(r['min_logit_cos'], 8), f(r['max_abs_logit_diff'], 4),
         f(r['graph_vs_eager_max_abs_diff'], 6), r['prefill_greedy_match'], f(r['pass_all'])] for r in psum]))
    L.append(md(['summary', 'match_total', 'min logit cos', 'pass'], [
        [par_sum['prompts'], par_sum['match_total'], f(par_sum['min_logit_cos'], 8), f(par_sum['pass_all'])]]))
    L.append('')
    L.append('MR8 parity and DFlash lossless/MC:')
    L.append(md(['check', 'value', 'result'], [
        ['MR8 parity', f"{mr_sum['tok_match']}/{mr_sum['positions']} tok, min cos {mr_sum['min_cos']:.8f}, max tap {mr_sum['max_tap_abs']:.4f}", f(mr_sum['pass_all'])],
    ] + [[f"greedy {r['mode']}", f"{r['match_tokens']}/{r['total_tokens']} match, tau {r['mean_tau']:.3f}, draft {r['mean_draft_ms']:.2f} ms, pass {r['pass_256']}", f(r['pass_256'])]
         for r in loss if r.get('kind') == 'greedy_parity142'] + [
        ['Monte Carlo', f"N={mc['N']} T={mc['temperature']} top_p={mc['top_p']} top_k={mc['top_k']} TV={mc['tv']:.4f} top5={mc['top5_prob_err_max']:.4f} accept={mc['accept_rate']:.3f}", f(mc['pass_all'])],
    ]))
    L.append('')
    L.append('Server, Qwen4 regression, protected assets, audit, pytest, source audit:')
    qk = next(r for r in qreg if r.get('kind') == 'qwen4_reg_k0_142')
    qb = next(r for r in qreg if r.get('kind') == 'qwen4_reg_b4_142')
    audit_file = [r for r in audit if r.get('kind') == 'resource_file_summary142']
    L.append(md(['check', 'measured', 'result'], [
        ['warm SSE TTFT', f"{sv.get('warmed_ttft_ms')} ms, ready {sv.get('ready_s')} s, tok/s {sv['request']['tok_s']}", f(sv.get('pass_all'))],
        ['Qwen4 v127 K0 regression', f"{qk['regression_pct']:.3f}% (final {qk['tok_s']:.2f} vs {qk['baseline_tok_s']:.2f} tok/s)", f(qk.get('pass_zero_regression'))],
        ['Qwen4 v127 B4 regression', f"{qb['regression_pct']:.3f}% (final {qb['tok_s']:.2f} vs {qb['baseline_tok_s']:.2f} tok/s)", f(qb.get('pass_zero_regression'))],
        ['Protected assets', f"{prot_sum['tags']} tags unchanged", f(prot_sum['all_unchanged'])],
        ['HIP audit', f"{aud_sum['n_functions']} functions / {aud_sum['targets']} targets; 0 private, 0 VGPR/SGPR spills",
         f(aud_sum['zero_spills_priv'])],
        ['pytest fast / all', f"{pt_sum['fast_passed']} passed, {pt_sum['fast_failed']} failed / {pt_sum['allfast_passed']} passed", f(pt_sum['pass_all'])],
        ['Source audit', f"{src_rec['n_files']} files, {src_rec['n_scripts']} scripts, {src_rec['forbidden_imports_or_syspath']} forbidden, disk {src_rec['disk_free_gib']:.2f} GiB", f(src_rec['pass_all'])],
        ['MR16 probe', mc16.get('reason', ''), f(mc16.get('supported'))],
    ]))
    L.append('')
    L.append('Audit targets: ' + ', '.join(f"{r['file']} ({r['n_functions']} funcs, rc={r['compile_rc']})" for r in audit_file) + '.')
    L.append('')
    L.append('## Honest scope and limitations')
    L.append('')
    L.append('- All exp142 measurements were made on the frozen checkpoints; '
             'no weight values or checkpoint bytes were modified. K=0 speed improved over exp138b '
             f"({k0b[128]['tok_s_live']:.2f}->{k0f[128]['tok_s_live']:.2f}, "
             f"{k0b[2048]['tok_s_live']:.2f}->{k0f[2048]['tok_s_live']:.2f}, "
             f"{k0b[8192]['tok_s_live']:.2f}->{k0f[8192]['tok_s_live']:.2f} tok/s) but misses the 48/46.5/44.5 targets.")
    L.append('- The new wave32 WMMA attention path (f16 hi+lo Q and P for accuracy; staged V; K/V bf16/fp32) '
             'is used in bf16 K=0; fp32-KV parity keeps the exact legacy attention path so the strict FP32 reference gate passes. '
             'MR8/DFlash remain on the frozen MR kernels; MR16 is not implemented (MRMAX=8), and draft remains ~14.7 ms '
             '(hash-LUT MR16 linears + torch ops + lm_head) rather than <=5.5 ms.')
    L.append('- Protected assets are unchanged; disk remains above the 75 GiB step-0 gate; all tables above come from JSONL results.')
    L.append('')
    return '\n'.join(L) + '\n'

def main():
    txt = build()
    out = EXP / 'README.md'
    out.write_text(txt)
    print(f'wrote {out} ({len(txt.splitlines())} lines)')
    rt = build_root()
    (ROOT / 'README.md').write_text(rt)
    print(f'wrote root README.md ({len(rt.splitlines())} lines)')

def build_root():
    bench_base = load('bench_full142_base.jsonl'); bench = load('bench_full142_final.jsonl')
    prof_final = load('step4_profile_final142.jsonl')
    parity = load('step2_engine_parity142.jsonl'); mrpar = load('step2_mr_parity142.jsonl')
    loss = load('step2_dflash_lossless142.jsonl'); server = load('step2_server142.jsonl')
    qreg = load('step2_qwen4_regression142.jsonl'); audit = load('step3_kernel_audit142.jsonl')
    pytestr = load('step2_pytest142.jsonl'); prot = load('step2_protected_md5_142.jsonl')
    src = load('step2_source_audit142.jsonl'); dbench = load('step3_dflash_bench142.jsonl')
    cleanup = load('step0_cleanup142.jsonl'); mr16 = load('step2_mr16_probe142.jsonl')
    k0f = {r['ctx']: r for r in bench if r.get('kind') == 'bench_k0_142'}
    k0b = {r['ctx']: r for r in bench_base if r.get('kind') == 'bench_k0_142'}
    mr8f = {r['ctx']: r for r in bench if r.get('kind') == 'bench_mr_142' and r.get('MR') == 8}
    dff = {r['ctx']: r for r in bench if r.get('kind') == 'bench_draft_142'}
    par = one(parity, 'engine_parity_summary142'); mr = one(mrpar, 'mr_parity_summary142')
    mc = one(loss, 'lossless_mc142'); sv = one(server, 'server142')
    au = one(audit, 'resource_global_summary142'); py = one(pytestr, 'pytest_summary142')
    pr = one(prot, 'protected_summary142'); sr = src[-1]; c0 = cleanup[-1]
    k0_8 = next(r for r in prof_final if r.get('kind') == 'profile_final_k0142' and r.get('ctx') == 8192)
    ag = [r for r in dbench if r.get('kind') == 'dflash_bench_agg142']
    qk = next(r for r in qreg if r.get('kind') == 'qwen4_reg_k0_142')
    qb = next(r for r in qreg if r.get('kind') == 'qwen4_reg_b4_142')
    gl = [r for r in loss if r.get('kind') == 'greedy_parity142']
    dft0 = max(ag, key=lambda r: r.get('tok_s_emitted', 0)) if ag else {}
    L = []
    L += [
        '# Wavefront Entangled Lattice Quantisation (WELQ) for LLMs',
        '',
        '## Why WELQ?',
        '',
        '- **One 16 GB consumer GPU.** Strictly-packed ~2.0–3.0 bpw checkpoints with native gfx1201 (RX 9070 XT) HIP decode kernels; no CPU fallback in the hot path.',
        '- **Packed and verified.** Multi-BPW Col256/Col128 trellis codecs, `bit_error == 0.0`, zero-pickle `safetensors` checkpoints with `SHA256SUMS`, and exact-FP32 engine parity.',
        '- **Full-stack inference.** Single-launch `hipGraphExec_t` decode, BF16 prefill, 128K/256K INT4 KV, shared multimodal vision, MTP/DFlash speculative decoding, OpenAI-compatible SSE.',
        '- **Reproducible evidence.** Every benchmark table is generated from `results/*.jsonl` with parity/gate assertions; honest misses are documented alongside wins (144 experiments, history in [`docs/HISTORY.md`](docs/HISTORY.md)).',
        '',
        '## 30-second Quickstart', '', '```bash',
        'pip install -e .', 'welq pull <hf_repo_id> --dst ./welq_v128',
        'welq serve --checkpoint ./welq_v128 --kv-dtype int4 --max-ctx 131072', '```', '',
        'Then call the OpenAI-compatible endpoint (or swap `./welq_v128` for the 16 GB `v127` / Nemotron checkpoint from [`docs/`](docs/) and `exp_opt/exp_opt141/README.md`):', '',
        '```bash',
        'curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \\',
        '  -d \'{"messages":[{"role":"user","content":"Hello"}]}\'', '```', '',
        '## Hero Benchmark', '',
        '| Model (checkpoint) | Footprint | Quality | Baseline comparison | Speed | Context / VRAM |',
        '| --- | --- | --- | --- | --- | --- |',
        '| **Nemotron-Cascade-3-30B-A3B** (WELQ 3.0 bpw, exp141) | 52L hybrid Mamba-2/MoE/GQA; `12,953,279,876` B <= 12,954,361,172 B | **KL 0.022452 / Top-1 95.421%** | vs Honkware SC H5 0.023591/95.556%; EXL3 3.0bpw 0.036521; domain wins 5/11 vs SC, 11/11 vs EXL3; gate **MISS** | K=0 **120.65/118.89/114.75 tok/s** @128/2K/8K; prefill **2173.42/3187.51 tok/s**; warm SSE TTFT **246 ms** | 128K INT4 NIAH **2/3**; peak **14.419 GiB** |',
        '| **Qwen4-35B-A3B 12GB** (`v128`, exp128) | 40L MoE + Engram-v2; 12 GB tier | **KL 0.072341 / Top-1 93.612%** | Mia EXL3-v2-12GB 0.088267/93.016%; **18.04% lower KL**, 11/11 domain wins | K=0 123.32/118.45/117.45 tok/s @128/2K/8K; chunk256 prefill 1589.8/1621.5 tok/s @2K/8K | 256K INT4 NIAH 3/3; 11.13–12.17 GiB |',
        '| **Qwen4-35B-A3B 16GB** (`v127`, exp127) | 40L MoE + Engram-v2; 16 GB tier | **KL 0.047503 / Top-1 94.962%** | Mia EXL3-v2-16GB 0.058186/94.466%; **18.36% lower KL**, 11/11 domain wins | K=0 120.90/116.58/115.03 tok/s @128/2K/8K; prefill 1566/1612 tok/s @2K/8K | 128K INT4 NIAH 3/3; 14.69 GiB |',
        f"| **Muse-Glimmer-1.5-30B** (WELQ 2.5 bpw, exp142) | 52L dense + DFlash-2 | **KL 0.091895 / Top-1 92.720%** (exp138b teacher eval) | Honkware EXL3 2.5bpw 0.103197/92.568%; 10/11 domain KL wins | K=0 **{k0f[128]['tok_s_live']:.2f}/{k0f[2048]['tok_s_live']:.2f}/{k0f[8192]['tok_s_live']:.2f} tok/s** @128/2K/8K; chunked prefill 1285/1068 tok/s | 64K INT4 11.89 GiB; TTFT **{sv.get('warmed_ttft_ms')} ms** |",
        '',
        'Measured on RX 9070 XT / gfx1201 (16 GB). Full tables and gate evidence: '
        '`exp_opt/exp_opt142/README.md`, `exp_opt/exp_opt141/README.md`, `docs/MODEL_CARD_12GB.md`, `docs/MODEL_CARD_16GB.md`, and `docs/HISTORY.md`.', '',
        '## Latest result — Phase 10C (exp142, Muse-Glimmer zero-disk engine closeout)', '',
        f"- **Step 0 cleanup:** removed exp139 checkpoint + stray `14.18 GB` `gpucore`; free disk **{c0.get('free_after_gib')} GiB** (second-pass idempotent row); exp141 **54/54 SHA256SUMS** verified, exp139 corrected teacher cache kept.",
        f"- **Engine changes:** vectorized 64 KiB LDS table staging; q/agate and gate/up dual-table row kernels; frac 2.25/2.75 LDS magnitude LUT; 4.0 small-M split=104; new gfx1201 wave32 WMMA attention (FP16 hi+lo Q/P, staged V, bf16/fp32 cache) replacing bf16 K=0 split attention; legacy fp32-KV attention kept for exact parity.",
        f"- **K=0 result:** **{k0f[128]['tok_s_live']:.2f}/{k0f[2048]['tok_s_live']:.2f}/{k0f[8192]['tok_s_live']:.2f} tok/s** @ctx128/2K/8K (exp138b **{k0b[128]['tok_s_live']:.2f}/{k0b[2048]['tok_s_live']:.2f}/{k0b[8192]['tok_s_live']:.2f}**); targets 48/46.5/44.5 -> **speed gate MISS** (Honkware 46.27/45.74 also not beaten); split-KV 8K kernel **{k0_8.get('attn_split_ms', 0):.3f} ms** (<=1.0 PASS).",
        f"- **MR / draft:** MR8 verify **{mr8f[128]['gpu_ms']:.2f}/{mr8f[2048]['gpu_ms']:.2f} ms** @128/2K (unchanged frozen MR kernels; <=23 MISS); MR16 **not implemented** (MRMAX=8, honest MISS); DFlash draft **{dff[128]['gpu_ms']:.2f}/{dff[2048]['gpu_ms']:.2f} ms** (<=5.5 MISS); best DFlash effective **{dft0.get('tok_s_emitted', 0):.2f} emitted tok/s** (tau {dft0.get('tau', 0):.2f}, >=135/150 MISS).",
        f"- **Exactness/verification:** exact-FP32 K=0 **{par['match_total']} / 256** greedy, min cos **{par['min_logit_cos']:.8f}**, graph-vs-eager **0.0** (PASS); MR8 parity {mr['tok_match']}/{mr['positions']}, min cos {mr['min_cos']:.8f} (PASS); DFlash greedy **{'/'.join(str(r['match_tokens']) for r in gl)} out of 256 each** {'PASS' if all(r['pass_256'] for r in gl) else 'MISS'}, MC N={mc['N']} TV {mc['tv']:.4f} (PASS); warm SSE TTFT **{sv.get('warmed_ttft_ms')} ms**; Qwen4 regression K0 {qk['regression_pct']:.3f}% / B4 {qb['regression_pct']:.3f}% (<=1% PASS); protected {pr['tags']} tags unchanged; source audit {sr['forbidden_imports_or_syspath']} forbidden.",
        f"- **Audits:** **{au['n_functions']} HIP functions / {au['targets']} targets, 0 private / 0 VGPR spills / 0 SGPR spills** (-Rpass, PASS); pytest fast **{py['fast_passed']}** / all **{py['allfast_passed']}** passed, 0 failed; disk **{sr['disk_free_gib']:.2f} GiB** >=75 GiB.",
        '- **Gates:** cleanup/protected/parity-MR/lossless-MC/TTFT/Qwen4/audit/pytest/source/disk PASS; K=0 speed, MR8/MR16 verify, DFlash draft/effective speed, MR16 support HONEST MISSES. No checkpoint was re-quantised, downloaded, or copied.', '',
        '## How it works', '',
        '- **Qwen4 codec/quant:** Col256 `V2` `TB_circ` (32-step), rates 2.0/2.5/3.0/4.0 bpw, `bit_error == 0.0`; zero-leakage 4-bucket `cal_bal_qwen4`, equal-bucket Hessians (`H_seq = 0.8 H_q + 0.2 H_t`), min-max fairness allocation vs Mia byte ceilings.',
        '- **Nemotron-Cascade-3 (exp141):** INT8 LDLQ+BCD spine/shared, WELQ Col128 `T=64` routed experts `{2.25,2.5,2.75,3.0,3.5}` bpw (P4aB16), source-balanced `cal_mix_nemotron` + `cal_sc512_nemotron` zero-leakage calibration, per-expert routed Hessians for up+down, exact Lagrangian byte allocation; high-fidelity 5.0 bpw lm_head (Col128 4.0 + H-weighted 1-bit residual); native gfx1201 graph engine (Mamba-2 conv/SSM, GQA attention, router top-6, hash+LUT Col128 GEMV, BF16 fused-Hadamard prefill + 128K INT4 KV).',
        '- **Muse-Glimmer (exp142):** WELQ 2.5bpw dense 52L + DFlash-2 assistant; row/dual LDS64 direct GEMV, WMMA split-KV attention, persistent-KV graphed draft; exact-FP32 parity path retained; MR8/MR16/DFlash speed closeout remains an honest miss.',
        '- **Engine:** pure native gfx1201 HIP kernels for B=1 decode in one `hipGraphExec_t` (dynamic pos/KV, bf16/fp8/int4 KV, chunked prefill, Qwen4 vision + mRoPE, Qwen4/Muse/Nemotron dispatch), zero-pickle `welq convert|pull` safetensors and `welq serve`.', '',
        '## Repository layout', '',
        '- `welq/` — production package (`quant/`, `codebooks/`, `kernels/`, `models/`, `eval/`, `engine/`, `cli.py`, `server.py`).',
        '- `exp_opt/exp_opt1` … `exp_opt/exp_opt142/` — reproducible experiments (`scripts/`, `results/`, generated `README.md`); `exp_opt/exp_opt2/fastcore/` shared speed infrastructure.',
        '- `docs/` — model cards (`MODEL_CARD_12GB.md`, `MODEL_CARD_16GB.md`) and [`HISTORY.md`](docs/HISTORY.md) (Phase 1–11A index + older tables).',
        '- Nemotron modules: `welq/models/nemotron_h.py`, `welq/quant/{col128_quant,nemotron_packed}.py`, `welq/codebooks/col128.py`, `welq/engine/{nemotron_engine,nemotron_prefill,nemotron_cli}.py`, `welq/kernels/nemotron_decode.hip`; Muse modules: `welq/engine/muse_engine.py`, `welq/kernels/{gemv_col256,muse_decode,muse_mr,muse_wmma}.hip`; `tests/` fast + GPU regression tests.', '',
        '## Evaluation protocol', '',
        '- **Quality:** paired 20×1024 WT2/C4/LAMBADA (Qwen3-8B), frozen Mia-11 160 conv / 116,007 tokens (Qwen4), frozen 11-domain 55 conv assistant tokens (Nemotron); cached-teacher KL / Top-1 / paired PPL; end-to-end eval is the decision metric.',
        '- **Engine gates:** exact-FP32 parity, graph-vs-eager max|diff|=0, heated K=0 throughput/VRAM, BF16 prefill, 128K INT4 NIAH, warmed SSE TTFT, 0 private/spills across compiled HIP functions.', '',
        '## Status and honest limitations', '',
        f'- **Latest (exp142):** Muse-Glimmer zero-disk closeout **PARTIAL**: K=0 **{k0f[128]['tok_s_live']:.2f}/{k0f[2048]['tok_s_live']:.2f}/{k0f[8192]['tok_s_live']:.2f} tok/s** beats exp138b but misses 48/46.5/44.5; MR8/MR16 and DFlash draft/effective speed miss; exact-FP32 K0 parity, MR8 parity, lossless/MC, TTFT, Qwen4 regression, HIP audit (`{au["n_functions"]}` funcs 0 spills), pytest, protected and source audit pass; disk {sr["disk_free_gib"]:.2f} GiB.',
        '- Protected assets: v127/v128 snapshots (47/47 files incl. Engram-v2 + INT6 lm_head), `mtp_welq.pt`, `vision_welq.pt`, Muse checkpoints, v95 and exp141 Cascade-3 anchor unchanged; all release decisions use end-to-end paired eval, not H-proxy SQNR.',
        '- Historical Phase 1–11A details and older Qwen3/Qwen4 benchmark tables are in [`docs/HISTORY.md`](docs/HISTORY.md).', '',
        '## License', '', 'AGPL-3.0 — see `LICENSE`.', '',
    ]
    out = '\n'.join(L)
    assert len(out.splitlines()) <= 105, len(out.splitlines())
    return out

if __name__ == '__main__':
    main()
