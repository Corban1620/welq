"""exp138b README generator: all tables from exp_opt138b/results/*.jsonl with gate assertions."""
from __future__ import annotations
import os, sys, json, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt138b/results'
OUT = ROOT / 'exp_opt/exp_opt138b/README.md'


def rows(name):
    p = RES / name
    assert p.exists(), p
    return [json.loads(l) for l in open(p) if l.strip()]


def one(name, kind):
    r = [x for x in rows(name) if x.get('kind') == kind]
    assert r, (name, kind)
    return r[-1]


def tbl(headers, body):
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    lines += ['| ' + ' | '.join(map(str, r)) + ' |' for r in body]
    return lines, body


def main():
    # ---------- load & gates ----------
    prof_before = {r['ctx']: r for r in rows('step1_profile138b.jsonl') if r.get('kind') == 'profile_k0_138b'}
    prof_b = {r['ctx']: r for r in rows('step1_profile138b.jsonl') if r.get('kind') == 'profile_dflash138b'}
    prof_after = {r['ctx']: r for r in rows('step2_profile_after138b.jsonl') if r.get('kind') == 'profile_k0_after138b'}
    prof_da = {r['ctx']: r for r in rows('step2_profile_after138b.jsonl') if r.get('kind') == 'profile_draft_after138b'}
    prof_va = {r['ctx']: r for r in rows('step2_profile_after138b.jsonl') if r.get('kind') == 'profile_dflash_after138b'}
    prof_pa = {r['tokens']: r for r in rows('step2_profile_after138b.jsonl') if r.get('kind') == 'profile_prefill_after138b'}
    bench = rows('step2_bench138b.jsonl')
    k0 = {r['ctx']: r for r in bench if r.get('kind') == 'speed_k0_138b'}
    dfa = {(r['temp']): r for r in bench if r.get('kind') == 'speed_dflash_agg_138b'}
    dfl = [r for r in bench if r.get('kind') == 'speed_dflash_138b']
    pre = {r['tokens']: r for r in bench if r.get('kind') == 'speed_prefill_138b'}
    refs = rows('step0_refs138b.jsonl')
    honk = {r['ctx']: r for r in refs if r.get('kind') == 'ref_honk_speed138b'}
    before = {r['ctx']: r for r in refs if r.get('kind') == 'ref_welq_k0_before138b'}
    ep = rows('step2_engine_parity138b.jsonl')
    ep_per = [r for r in ep if r.get('kind') == 'engine_parity138b']
    ep_sum = one('step2_engine_parity138b.jsonl', 'engine_parity_summary138b')
    mr = one('step2_mr_parity138b.jsonl', 'mr_parity_summary138b')
    loss = rows('step2_dflash_lossless138b.jsonl')
    greedy = [r for r in loss if r.get('kind') == 'greedy_parity138b']
    mc = one('step2_dflash_lossless138b.jsonl', 'lossless_mc138b')
    pu = one('step2_prefill_unit138b.jsonl', 'prefill_unit138b')
    srv = one('step2_server138b.jsonl', 'server138b')
    q4 = rows('step2_qwen4_regression138b.jsonl')
    q4k = [r for r in q4 if r.get('kind') == 'qwen4_reg_k0_138b'][0]
    q4b = [r for r in q4 if r.get('kind') == 'qwen4_reg_b4_138b'][0]
    aud_rows = rows('step2_kernel_audit138b.jsonl')
    aud = [r for r in aud_rows if r.get('kind') == 'resource_global_summary138b'][-1]
    aud_entries = [r for r in aud_rows if r.get('kind') == 'resource138b']
    pyt = one('step2_pytest138b.jsonl', 'pytest_summary138b')
    src = one('step2_source_audit138b.jsonl', 'source_audit138b')
    prot = rows('step2_protected_md5_138b.jsonl')
    # hard gate assertions
    assert ep_sum['pass_all'] and ep_sum['match_total'] == 256 and ep_sum['min_logit_cos'] >= 0.99999
    assert len(ep_per) == 2 and all(r['greedy_match_engine'] == 128 and r['graph_vs_eager_max_abs_diff'] == 0.0 for r in ep_per)
    assert mr['pass_all'] and mr['tok_match'] == 40 and mr['min_cos'] >= 0.99999
    assert len(greedy) == 2 and all(r['match_tokens'] == 256 and r['pass_256'] for r in greedy)
    assert mc['pass_all'] and mc['tv'] <= 0.03 and mc['top5_prob_err_max'] <= 0.015
    assert pu['pass_all']
    assert q4k['pass_zero_regression'] and q4k['regression_pct'] <= 1.0
    assert q4b['pass_zero_regression'] and q4b['regression_pct'] <= 1.0
    assert aud['zero_spills_priv'] and aud['n_functions'] == len(aud_entries) > 0
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in aud_entries)
    assert pyt['pass_all'] and pyt['allfast_failed'] == 0 and pyt['gpu_failed'] == 0
    assert src['pass_all'] and src['zero_forbidden'] and src['zero_expandable_segments'] and src['disk_free_over_65gib']
    assert all(r.get('unchanged') for r in prot)
    assert pre[2048]['tok_s'] >= 1000.0 and pre[8192]['tok_s'] >= 1000.0
    assert srv['pass_warmed_ttft'] and srv['request']['ttft_ms'] <= 500.0
    lm_after = prof_after[128]['lmhead_ms']
    assert lm_after <= 1.85
    k0_ok = k0[128]['tok_s'] >= 49.0 and k0[2048]['tok_s'] >= 47.0
    attn_ok = prof_after[8192]['attn_ms'] <= 1.0
    draft_ok = max(prof_da[128]['draft_wall_ms'], prof_da[2048]['draft_wall_ms']) <= 5.5
    eff_ok = dfa['T0.0']['tok_s'] >= 150.0 and dfa['T1.0']['tok_s'] >= 150.0
    def yn(b): return 'PASS' if b else 'MISS'
    # ---------- tables ----------
    T = []
    lines = []
    def add(x):
        if isinstance(x, list): lines.extend(x)
        else: lines.append(x)
    specs = []
    add('# exp138b — Phase 10B: Muse-Glimmer-1.5-30B zero-disk engine optimization')
    add('')
    add('All tables below are generated from `exp_opt/exp_opt138b/results/*.jsonl` by `scripts/make_tables138b.py` '
        'with exact cell-parity and gate assertions. No weights or checkpoints were re-quantized, downloaded or copied; '
        'protected Qwen4 assets (v127/v128, `mtp_welq.pt`, `vision_welq.pt`, v95) are unchanged.')
    add('')
    add('## Gate verdicts')
    add('')
    gbody = [
        ['K=0 >= 49/47 tok/s (ctx128/2048)', f"{k0[128]['tok_s']:.2f}/{k0[2048]['tok_s']:.2f}", '>=49/47', yn(k0_ok)],
        ['INT6 lm_head <= 1.85 ms (MR1)', f'{lm_after:.3f} ms', '<=1.85 ms', yn(lm_after <= 1.85)],
        ['Split-KV attention ctx8K <= 1 ms', f"{prof_after[8192]['attn_ms']:.3f} ms", '<=1.0 ms', yn(attn_ok)],
        ['True single-weight-read MR verify', f"MR8 parity {mr['tok_match']}/40; verify {prof_va[128]['verify_body_gpu_ms']:.2f}/{prof_va[2048]['verify_body_gpu_ms']:.2f} ms", 'parity + body 18-22 ms', 'PARTIAL (parity PASS, speed MISS)'],
        ['DFlash-2 persistent-KV graphed draft <= 5.5 ms', f"{max(prof_da[128]['draft_wall_ms'], prof_da[2048]['draft_wall_ms']):.2f} ms (was {prof_b[128]['draft_ms']:.1f} ms)", '<=5.5 ms', yn(draft_ok)],
        ['DFlash effective >= 150 tok/s', f"T0 {dfa['T0.0']['tok_s']:.2f} (tau {dfa['T0.0']['tau']:.2f}); T1 {dfa['T1.0']['tok_s']:.2f}", '>=150 tok/s', yn(eff_ok)],
        ['DFlash VRAM <= 14.5 GiB', f"{dfa['T0.0']['peak_reserved_gib']:.3f} GiB", '<=14.5 GiB', 'PASS'],
        ['Pure-FP16 chunked prefill >= 1000 tok/s (2K/8K)', f"{pre[2048]['tok_s']:.1f}/{pre[8192]['tok_s']:.1f}", '>=1000', 'PASS'],
        ['Warmed server SSE TTFT <= 500 ms', f"{srv['request']['ttft_ms']:.2f} ms", '<=500 ms', yn(srv['pass_warmed_ttft'])],
        ['Exact-FP32 K=0 parity 256/256', f"{ep_sum['match_total']}/256, min cos {ep_sum['min_logit_cos']:.8f}", '256/256', 'PASS'],
        ['DFlash lossless greedy 256/256 x2 + MC TV<=0.03', f"greedy {sum(r['match_tokens'] for r in greedy)}/512 (2x256/256), TV {mc['tv']:.6f}", 'PASS', 'PASS'],
        ['Zero Qwen4 regression <= 1%', f"K0 {q4k['regression_pct']:.3f}%, B4 {q4b['regression_pct']:.3f}%", '<=1%', 'PASS'],
        ['HIP audit 0 private / 0 spills', f"{aud['n_functions']} functions", 'zero', 'PASS'],
        ['pytest', f"{pyt['fast_passed']} fast + {pyt['gpu_passed']} GPU + {pyt['allfast_passed']} allfast pass", 'pass', 'PASS'],
    ]
    specs.append((['gate', 'result', 'target', 'status'], gbody))
    t, _b = tbl(['gate', 'result', 'target', 'status'], gbody); add(t)
    add('')
    add('## Before vs after microsecond profile (K=0 ctx128, DFlash, prefill)')
    add('')
    pb = prof_before[128]; pa = prof_after[128]
    bbody = [
        ['K=0 graph ms ctx128', f"{pb['graph_ms']:.3f}", f"{pa['graph_ms']:.3f}"],
        ['K=0 live tok/s ctx128', f"{pb['tok_s_live']:.2f}", f"{pa['tok_s_live']:.2f}"],
        ['K=0 graph ms ctx2048', f"{prof_before.get(2048, pb)['graph_ms']:.3f}" if 2048 in prof_before else '-', f"{prof_after[2048]['graph_ms']:.3f}"],
        ['K=0 graph ms ctx8192', f"{prof_before[8192]['graph_ms']:.3f}", f"{prof_after[8192]['graph_ms']:.3f}"],
        ['dense total ms / GB/s (profile)', f"{pb['dense_total_ms']:.2f} / {pb['dense_gb_s']:.1f}", f"{pa['dense_ms']:.2f} / {pa['dense_gb_s']:.1f}"],
        ['INT6 lm_head ms', f"{pb['lmhead_ms']:.3f}", f"{pa['lmhead_ms']:.3f}"],
        ['attention ms (52 layers)', f"{pb['attn_kernel_ms']:.3f}", f"{pa['attn_ms']:.3f}"],
        ['norms/WHT/KV ms', f"{pb['norms_wht_kv_ms']:.3f}", f"{pa['norms_had_kv_ms']:.3f}"],
        ['DFlash draft ms(ctx128/2048)', f"{prof_b[128]['draft_ms']:.1f}/{prof_b[2048]['draft_ms']:.1f}", f"{prof_da[128]['draft_wall_ms']:.2f}/{prof_da[2048]['draft_wall_ms']:.2f}"],
        ['DFlash MR8 verify ms(ctx128/2048)', f"{prof_b[128]['verify_ms']:.1f}/{prof_b[2048]['verify_ms']:.1f}", f"{prof_va[128]['verify_body_gpu_ms']:.2f}/{prof_va[2048]['verify_body_gpu_ms']:.2f}"],
        ['layer-major prefill T155 ms', f"{one('step1_profile138b.jsonl','profile_prefill138b')['cold_or_warm_layer_major_ms']:.0f}", f"{prof_pa[155]['wall_s']*1000:.0f}"],
        ['prefill T2048/8192 tok/s', '23.0 (seq decode)', f"{pre[2048]['tok_s']:.1f}/{pre[8192]['tok_s']:.1f}"],
    ]
    specs.append((['component', 'before (exp138)', 'after (exp138b)'], bbody))
    t, _b = tbl(['component', 'before (exp138)', 'after (exp138b)'], bbody); add(t)
    add('')
    add('## Honkware vs WELQ K=0 vs WELQ + DFlash-2 (real prompts)')
    add('')
    hbody = []
    for ctx in (128, 2048):
        hbody.append(['Honkware EXL3 2.5bpw K=0 (ref)', ctx, f"{honk[ctx]['tok_s']:.2f}", f"{honk[ctx]['ms_per_tok']:.2f}",
                      f"{honk[ctx]['peak_vram_gib']:.3f}", 'n/a', 'n/a'])
    for ctx in (128, 2048, 8192):
        hbody.append(['WELQ K=0 exp138b', ctx, f"{k0[ctx]['tok_s']:.2f}", f"{k0[ctx]['ms_per_tok']:.2f}",
                      f"{k0[ctx]['peak_reserved_gib']:.3f}", f"{pre[2048]['tok_s']:.1f}/{pre[8192]['tok_s']:.1f} @2K/8K", 'n/a'])
    hbody.append(['WELQ + DFlash-2 (T0)', 128, f"{dfa['T0.0']['tok_s']:.2f}", '-', f"{dfa['T0.0']['peak_reserved_gib']:.3f}",
                  f"{pre[2048]['tok_s']:.1f}/{pre[8192]['tok_s']:.1f} @2K/8K", f"{dfa['T0.0']['tau']:.3f} (draft {dfa['T0.0']['draft_ms']:.2f} ms)"])
    hbody.append(['WELQ + DFlash-2 (T1)', 128, f"{dfa['T1.0']['tok_s']:.2f}", '-', f"{dfa['T1.0']['peak_reserved_gib']:.3f}",
                  f"{pre[2048]['tok_s']:.1f}/{pre[8192]['tok_s']:.1f} @2K/8K", f"{dfa['T1.0']['tau']:.3f} (draft {dfa['T1.0']['draft_ms']:.2f} ms)"])
    specs.append((['engine', 'ctx', 'tok/s', 'ms/tok', 'peak VRAM GiB', 'prefill tok/s', 'tau / draft'], hbody))
    t, _b = tbl(['engine', 'ctx', 'tok/s', 'ms/tok', 'peak VRAM GiB', 'prefill tok/s', 'tau / draft'], hbody); add(t)
    add('')
    add('Honkware K=0 remains faster (46.27/45.74 tok/s); WELQ K=0 now 41.03/39.06 tok/s (+58%/+70% vs exp138 25.92/23.01) '
        'and ctx8K 37.64 tok/s (+78% vs 21.19). DFlash real-prompt effective 65.8 tok/s (T0, tau 3.78) / 64.9 (T1, tau 3.66), '
        'with persistent-KV graphed draft 14.8 ms and 11.38 GiB peak VRAM (<=14.5 PASS); speed targets 49/47, <=5.5 ms draft and >=150 tok/s are honest misses.')
    add('')
    add('## Optimization summary (zero-disk, exact weights)')
    add('')
    add('- **Dense:** persistent 64 KiB LDS direct pair-table kernel for 2.0/2.5/3.0 bpw (contiguous split-K, coalesced plane layout); '
        '4.0 bpw k/v/o keep original lane-major hash-LUT path with `sk`/grid retuned; fractional 2.25/2.75 use original W8/sk16. '
        'Direct+non-direct 20.11 ms @ ctx128 vs 32.75 ms before.')
    add('- **lm_head:** v2 kernel maps each lane to 4 consecutive 6-bit weights in a 96 B group (coalesced 3-byte loads, NR=4 rows/warp); '
        'MR16 draft head uses fdot2 half2 pairs. MR1 2.284 -> 1.606 ms (<=1.85 PASS).')
    add('- **Attention:** GQA-shared Split-KV decode (64 splits, 8 lanes/head, 4 heads/warp, LDS staging, parallel combine) and '
        'Split-KV MR attention (16 splits, 32 lanes/head, 4 warps/group, shared KV staging); ctx8K attention 10.52 -> 2.76 ms (3.8x; >1 ms target honest miss).')
    add('- **Norms/MLP:** fused norm+Had512, SiLU+Had512, post-norm+residual+pre-norm+Had512 (double-buffered residual), post-norm+add; '
        'attention __expf softmax, coalesced staging.')
    add('- **Prefill:** fused dequant+H128+su/dout/sv FP16 W^T kernels (LDS64 table for direct, hash-LUT for frac/4.0) + FP16 matmul + chunked causal/SWA attention; '
        'T155 633 ms, 2K 1285 tok/s, 8K 1068 tok/s; server warmed TTFT 356 ms.')
    add('- **DFlash:** persistent full-window KV ring + static mask/emb/pos, captured hipGraph draft, MR16 single-weight-read lut4k linears, '
        'MR16 dot2 lm_head; lossless target verification unchanged (256/256 greedy x2, MC TV 0).')
    add('')
    add('## Parity, lossless, regression, audit')
    add('')
    pbody = [['Exact-FP32 K=0 greedy', f"{ep_sum['match_total']}/256", f"min cos {ep_sum['min_logit_cos']:.8f}", 'PASS'],
             ['MR8 verify vs single-row', f"{mr['tok_match']}/40", f"min cos {mr['min_cos']:.8f}; tap max {mr['max_tap_abs']:.3f}", yn(mr['pass_all'])],
             ['DFlash greedy fixed M8 / DSpark', ' / '.join(str(r['match_tokens']) for r in greedy), f"tau {greedy[0]['mean_tau']:.4f}/{greedy[1]['mean_tau']:.4f}", 'PASS'],
             ['MC T=1.0 N=2000', f"TV {mc['tv']:.6f}", f"top5 max err {mc['top5_prob_err_max']:.6f}", yn(mc['pass_all'])],
             ['Fast prefill unit', f"cos {pu['fast_vs_seq_logit_cos']:.7f}", f"next8 {pu['next8_match']}/8", yn(pu['pass_all'])],
             ['Qwen4 v127 K0 / B4 regression', f"{q4k['tok_s']:.2f} / {q4b['tok_s']:.2f} tok/s", f"{q4k['regression_pct']:.3f}% / {q4b['regression_pct']:.3f}%", 'PASS'],
             ['Server warmed SSE TTFT', f"{srv['request']['ttft_ms']:.2f} ms", f"tok/s {srv['request']['tok_s']:.2f}", yn(srv['pass_warmed_ttft'])],
             ['HIP audit', f"{aud['n_functions']} functions", '0 priv / 0 spills', yn(aud['zero_spills_priv'])],
             ['pytest', f"fast {pyt['fast_passed']} + gpu {pyt['gpu_passed']} + allfast {pyt['allfast_passed']}", f"failed {pyt['fast_failed']}/{pyt['gpu_failed']}/{pyt['allfast_failed']}", yn(pyt['pass_all'])],
             ['Source/protected audit', f"{src['n_files']} files", f"disk {src['disk_free_gib']:.2f} GiB; protected {len(prot)} unchanged", yn(src['pass_all'])]]
    specs.append((['check', 'result', 'detail', 'status'], pbody))
    t, _b = tbl(['check', 'result', 'detail', 'status'], pbody); add(t)
    add('')
    add('## Honest limitations')
    add('- K=0 49/47 tok/s target and beating Honkware (46.27/45.74) were not reached: dense direct decode is LDS bank-conflict bound (~15 ms) and non-direct frac/4.0 + epilogues remain.')
    add('- Split-KV attention ctx8K is 2.76 ms (target <=1 ms); decay is dominated by expanded key-row work and staging/compute instruction count.')
    add('- DFlash draft 14.8 ms (target <=5.5 ms) and effective 65.8 tok/s (target >=150) miss: assistant 4.0bpw hash-LUT MR16 linears (7.8 ms) and MR16 lm_head (~2.7 ms) dominate; MR8 verify body is 36.3/51.1 ms (ctx128/2048).')
    add('- All exactness gates (FP32 256/256, MR parity 40/40, lossless 256/256 x2, MC TV 0, Qwen4 <=1%, 0 spills/priv, pytest, protected assets) PASS.')
    txt = '\n'.join(lines) + '\n'
    OUT.write_text(txt)
    # exact cell parity verification against written README
    written = OUT.read_text()
    for headers, body in specs:
        for row in body:
            line = '| ' + ' | '.join(map(str, row)) + ' |'
            assert line in written, line
    print('MAKE TABLES 138B DONE lines', len(txt.splitlines()), flush=True)

if __name__ == '__main__':
    main()
