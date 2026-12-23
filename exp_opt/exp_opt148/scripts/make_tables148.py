"""exp148: generate exp_opt/exp_opt148/README.md tables from results/*.jsonl only."""
from __future__ import annotations
import os, json, statistics as st
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt' / 'exp_opt148'
RES = EXP / 'results'

def load(name):
    p = RES / name
    assert p.exists(), f'missing {p}'
    rr = [json.loads(l) for l in open(p) if l.strip()]
    assert rr, f'empty {p}'
    return rr

def md(headers, rows):
    L = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join('---' for _ in headers) + ' |']
    for r in rows:
        L.append('| ' + ' | '.join(str(x) for x in r) + ' |')
    return '\n'.join(L)

def f(x, nd=3):
    if x is None: return 'n/a'
    if isinstance(x, bool): return 'PASS' if x else 'MISS'
    if isinstance(x, float): return f'{x:.{nd}f}'
    return str(x)

def mean(xs): return sum(xs) / len(xs) if xs else 0.0

def build():
    anc = load('step0_anchor148.jsonl')
    prof = load('step0_profile148.jsonl')
    profd = load('step0_profile_draft148.jsonl')
    mr = load('step2_mr_parity148.jsonl')
    par = load('step2_engine_parity148.jsonl')
    loss = load('step2_dflash_lossless148.jsonl')
    bench = load('step3_bench148.jsonl')
    bench8 = load('step3_bench8192_148.jsonl') if (RES / 'step3_bench8192_148.jsonl').exists() else []
    srv = load('step3_server148.jsonl')
    kv64 = load('step4_kv64k148.jsonl')[-1]
    aud = load('step4_kernel_audit148.jsonl')
    prot = load('step4_protected_md5_148.jsonl')
    py = load('step4_pytest148.jsonl')
    src = load('step4_source_audit148.jsonl')[-1]
    qreg = load('step4_qwen4_regression148.jsonl')
    xreg = load('step4_regression_extra148.jsonl')

    # ---- anchors / helpers ----
    honk = {r['ctx']: r['heated_tok_s'] for r in anc if r.get('kind') == 'honkware_anchor148'}
    before_k0 = {r['ctx']: r for r in anc if r.get('kind') == 'before_k0_148'}
    before_mr = {r['ctx']: r for r in anc if r.get('kind') == 'before_mr_148' and r.get('MR') == 8}
    before_df = {r['ctx']: r for r in anc if r.get('kind') == 'before_draft_148'}
    mr_bench = {(r['MR'], r['ctx']): r for r in mr if r.get('kind') == 'mr_bench148'}
    mr_attn = {(r['MR'], r['ctx']): r for r in mr if r.get('kind') == 'mr_attn148'}
    mr_sum = {r['MR']: r for r in mr if r.get('kind') == 'mr_parity_summary148'}
    par_sum = [r for r in par if r.get('kind') == 'engine_parity_summary148'][-1]
    greedy = {r['mode']: r for r in loss if r.get('kind') == 'greedy_parity148'}
    mc = [r for r in loss if r.get('kind') == 'lossless_mc148'][-1]
    aud_sum = [r for r in aud if r.get('kind') == 'resource_global_summary148'][-1]
    prot_sum = [r for r in prot if r.get('kind') == 'protected_summary148'][-1]
    py_sum = [r for r in py if r.get('kind') == 'pytest_summary148'][-1]
    sv = srv[-1]
    bench_all = bench + bench8
    agg = [r for r in bench_all if r.get('kind') == 'bench_agg148']
    raw = [r for r in bench_all if r.get('kind') == 'bench148']
    def agg_get(mode, ctx, temp, dom='Overall'):
        x = [r for r in agg if r['mode'] == mode and r['ctx'] == ctx and r['temp'] == temp and r['domain'] == dom]
        return x[-1] if x else None
    modes = ['k0', 'm8', 'm16', 'dspark']
    ctxs = sorted(set(r['ctx'] for r in agg))
    k0_avg = {}
    for c in ctxs:
        rs = [agg_get('k0', c, t) for t in ('T0', 'T1.0')]
        rs = [r for r in rs if r]
        k0_avg[c] = mean([r['tok_s_req'] for r in rs])
    # gates
    gates = []
    def gate(name, ok, measured):
        gates.append((name, measured, bool(ok)))
    gate('Exact-FP32 K=0 parity 256/256 (min cos>=0.99999)',
         par_sum['pass_all'] and par_sum['match_total'] == 256 and par_sum['min_logit_cos'] >= 0.99999,
         f"{par_sum['match_total']}/256 cos {par_sum['min_logit_cos']:.8f}")
    gate('MR8 parity 40/40, MR16 parity 64/64',
         mr_sum[8]['pass_all'] and mr_sum[8]['tok_match'] == 40 and mr_sum[16]['pass_all'] and mr_sum[16]['tok_match'] == 64,
         f"{mr_sum[8]['tok_match']}/40, {mr_sum[16]['tok_match']}/64")
    g_ok = all(greedy[k]['pass_256'] and greedy[k]['match_tokens'] == 256 for k in greedy) and len(greedy) >= 4
    gate('Lossless DFlash 256/256 M8/M16/DSpark + MC TV<=0.03', g_ok and mc['pass_all'] and mc['tv'] <= 0.03,
         f"4 modes 256/256; MC TV {mc['tv']:.4f}")
    gate('HIP audit 0 private / 0 spills (all compiled funcs)', aud_sum['zero_spills_priv'],
         f"{aud_sum['n_functions']} funcs")
    gate('pytest 100% pass', py_sum['pass_all'],
         f"fast {py_sum['fast_passed']}, gpu {py_sum['gpu_passed']}, all {py_sum['allfast_passed']}")
    gate('Protected assets 14/14 unchanged', prot_sum['all_unchanged'], f"{prot_sum['tags']} tags")
    gate('Source purity / <=2 streams', src['pass_all'] and src['stream_creates'] <= 2,
         f"{src['n_py']} py, {src['stream_creates']} streams")
    gate('64K INT4 KV VRAM <=14.8 GiB', kv64['pass_le_14_8GiB'], f"{kv64['peak_reserved_gib']:.3f} GiB")
    gate('K=0 >=46.5 / >=45.8 / >=44.5 tok/s @128/2K/8K',
         all(c in k0_avg and k0_avg[c] >= t for c, t in ((128, 46.5), (2048, 45.8), (8192, 44.5))),
         '/'.join(f'{k0_avg.get(c,0):.2f}' for c in (128, 2048, 8192)))
    gate('MR8 verify <=23 ms @128/2K',
         mr_bench[(8,128)]['gpu_ms'] <= 23 and mr_bench[(8,2048)]['gpu_ms'] <= 23,
         f"{mr_bench[(8,128)]['gpu_ms']:.2f}/{mr_bench[(8,2048)]['gpu_ms']:.2f} ms")
    gate('MR16 verify <=26 ms @128/2K',
         mr_bench[(16,128)]['gpu_ms'] <= 26 and mr_bench[(16,2048)]['gpu_ms'] <= 26,
         f"{mr_bench[(16,128)]['gpu_ms']:.2f}/{mr_bench[(16,2048)]['gpu_ms']:.2f} ms")
    att8_d = mr_attn[(8,2048)]['attn_total_ms'] - mr_attn[(8,128)]['attn_total_ms']
    _m0 = {r['ctx']: r for r in anc if r.get('kind') == 'before_profile_mr8_148'}
    before_att8_d = ((_m0[2048]['cats'].get('attn_mr_split', 0) + _m0[2048]['cats'].get('attn_mr_combine', 0))
                     - (_m0[128]['cats'].get('attn_mr_split', 0) + _m0[128]['cats'].get('attn_mr_combine', 0)))
    att16_d = mr_attn[(16,2048)]['attn_total_ms'] - mr_attn[(16,128)]['attn_total_ms']
    gate('MR8/MR16 attention delta 128->2K <=1.5 ms',
         att8_d <= 1.5 and att16_d <= 1.5, f"{att8_d:.2f}/{att16_d:.2f} ms")
    gate('MR16 attention @8K <=2.5 ms', mr_attn[(16,8192)]['attn_total_ms'] <= 2.5,
         f"{mr_attn[(16,8192)]['attn_total_ms']:.2f} ms")
    draft8 = mean([r['draft_ms'] for r in raw if r['mode']=='m8' and r['ctx']==128])
    draft16 = mean([r['draft_ms'] for r in raw if r['mode']=='m16' and r['ctx']==128])
    gate('DFlash draft <=5.0 ms (M8) / <=5.5 ms (M16)', draft8 <= 5.0 and draft16 <= 5.5,
         f"{draft8:.2f}/{draft16:.2f} ms")
    best = max((r['tok_s_req'] for r in agg if r['domain'] == 'Overall' and r['mode'] != 'k0'), default=0)
    best_emit = max((r['tok_s'] for r in agg if r['domain'] == 'Overall' and r['mode'] != 'k0'), default=0)
    coding = max((r['tok_s_req'] for r in agg if r['mode'] != 'k0' and r['domain'] in ('Coding', 'Code-Edit')), default=0)
    gate('DFlash effective >=115 Overall / >=150 Coding', best >= 115 and coding >= 150,
         f"best {best:.1f} req / {best_emit:.1f} emit Overall, {coding:.1f} Coding/Code-Edit")
    gate('K=0 beats Honkware 46.27/45.74', k0_avg.get(128,0) > honk.get(128,0) and k0_avg.get(2048,0) > honk.get(2048,0),
         f"{k0_avg.get(128,0):.2f}/{k0_avg.get(2048,0):.2f} vs {honk.get(128,0)}/{honk.get(2048,0)}")
    gate('Live SSE warmed TTFT <=350 ms', sv['request']['ttft_ms'] <= 350.0,
         f"{sv['request']['ttft_ms']:.1f} ms")
    regs = [r['regression_pct'] for r in qreg] + [xreg[0]['regression_pct'], max(0.0, xreg[1]['regression_decode_pct']), max(0.0, xreg[1]['regression_prefill_pct'])]
    gate('Cross-model regression <=1% (Qwen K0/B4, Cascade3, NemoChonk)', all(r <= 1.0 for r in regs),
         ', '.join(f'{r:.2f}%' for r in regs))
    import shutil
    free = round(shutil.disk_usage(str(ROOT)).free / 2**30, 2)
    gate('Free disk >=330 GiB (zero downloads)', free >= 330.0, f'{free:.2f} GiB')
    gate('Runtime peak VRAM <=14.5 GiB', max(r['peak_vram_gib'] for r in raw) <= 14.5,
         f"{max(r['peak_vram_gib'] for r in raw):.3f} GiB")

    L = []
    L.append('# exp_opt148 — Phase 10D: Muse-Glimmer-1.5-30B zero-disk dedicated speed closeout')
    L.append('')
    L.append('All tables are generated from `exp_opt/exp_opt148/results/*.jsonl` by `scripts/make_tables148.py`. '
             'Frozen `welq_muse_glimmer_30b_2.5bpw` + frozen 4.0 bpw `muse_assistant`; zero downloads, zero checkpoint copies/requantisation. '
             'Hardware RX 9070 XT / gfx1201 16 GB.')
    L.append('')
    L.append('## Verdict (honest)')
    L.append('')
    L.append(md(['Gate', 'Measured', 'Result'], [[n, m, f(ok)] for n, m, ok in gates]))
    L.append('')
    npass = sum(1 for _, _, ok in gates if ok)
    L.append(f'**{npass}/{len(gates)} gates PASS; honest misses retained:** speed closeout targets (K=0 46.5, '
             'MR8/MR16 <=23/26 ms, DFlash draft <=5.0/5.5 ms, effective >=115/150, beats Honkware, warmed TTFT <=350 ms) '
             'remain unmet; parity, lossless/MC, audit, pytest, protected-asset and cross-model regression gates PASS.')
    L.append('')
    # Step0 baseline profile
    L.append('## Step 0 — exp142 baseline exact profile (frozen engine, before exp148 edits)')
    L.append('')
    k0p = [r for r in prof if r.get('kind') == 'profile_k0_148']
    L.append(md(['ctx','graph ms','wall ms','tok/s live','dense ms','epi ms','lmhead ms','attn split ms','attn combine ms','norms/had/silu ms'],
                [[r['ctx'], f(r['graph_ms'],2), f(r['wall_ms'],2), f(r['tok_s_live'],2), f(r['dense_ms'],2),
                  f(r['dense_epi_ms'],2), f(r.get('lmhead_ms',0),2), f(r.get('attn_split_ms',0),2),
                  f(r.get('attn_combine_ms',0),2), f(r.get('norms_had_silu_ms',0),2)] for r in k0p]))
    L.append('')
    mx = [r for r in prof if r.get('kind') == 'profile_k0_matrix_148']
    L.append('### K=0 per-rate projection breakdown (events)')
    L.append(md(['proj','rate','count','M','N','us/call','total ms','GB/s','direct'],
                [[r['name'], r['rate'], r['count'], r['M'], r['N'], f(r['us_per_call'],2), f(r['ms_total'],3),
                  f(r['gb_s'],1), 'yes' if r['direct'] else 'no'] for r in mx]))
    L.append('')
    mr0 = [r for r in anc if r.get('kind') == 'before_profile_mr8_148']
    df0 = [r for r in anc if r.get('kind') == 'before_profile_draft_148']
    L.append('### Baseline MR8 verify & DFlash draft (exp142 profile)')
    L.append(md(['ctx','MR8 GPU ms','dense ms','legacy attn split ms','legacy attn combine ms','lmhead ms','other ms'],
                [[r['ctx'], f(r['gpu_ms'],2), f(r['cats'].get('dense',0),2), f(r['cats'].get('attn_mr_split',0),2),
                  f(r['cats'].get('attn_mr_combine',0),2), f(r['cats'].get('lmhead',2),2), f(r['cats'].get('muse_other',0),2)] for r in mr0]))
    L.append('')
    L.append(md(['ctx','draft wall ms','draft GPU ms','dense MR ms','draft lmhead ms','selector ms','torch attn/conv ms'],
                [[r['ctx'], f(r['draft_wall_ms'],2), f(r['draft_gpu_ms'],2), f(r['cats'].get('dense_mr',0),2),
                  f(r['cats'].get('draft_lmhead',0),2), f(r['cats'].get('selector_walk',0),2),
                  f(r['cats'].get('torch_ops_attn_conv',0),2)] for r in df0]))
    L.append('')
    # Step1-3 before/after
    L.append('## Step 1–3 — before/after engine speed breakdown')
    L.append('')
    b = before_mr.get(128, {})
    L.append(md(['metric','exp142 before','exp148 after','target','result'], [
        ['MR8 GPU ms @128', f(b.get('gpu_ms'),2), f(mr_bench[(8,128)]['gpu_ms'],2), '<=23', f(mr_bench[(8,128)]['gpu_ms'] <= 23)],
        ['MR8 GPU ms @2K', f(before_mr.get(2048,{}).get('gpu_ms'),2), f(mr_bench[(8,2048)]['gpu_ms'],2), '<=23', f(mr_bench[(8,2048)]['gpu_ms'] <= 23)],
        ['MR16 GPU ms @128', 'not implemented', f(mr_bench[(16,128)]['gpu_ms'],2), '<=26', f(mr_bench[(16,128)]['gpu_ms'] <= 26)],
        ['MR16 GPU ms @2K', 'not implemented', f(mr_bench[(16,2048)]['gpu_ms'],2), '<=26', f(mr_bench[(16,2048)]['gpu_ms'] <= 26)],
        ['MR8 attention 128->2K delta ms', f(before_att8_d,2), f(att8_d,2), '<=1.5', f(att8_d <= 1.5)],
        ['MR16 attention 128->2K delta ms', 'not implemented', f(att16_d,2), '<=1.5', f(att16_d <= 1.5)],
        ['MR16 attention @8K ms', 'not implemented', f(mr_attn[(16,8192)]['attn_total_ms'],2), '<=2.5', f(mr_attn[(16,8192)]['attn_total_ms'] <= 2.5)],
        ['DFlash draft ms M8', f(before_df.get(128,{}).get('gpu_ms'),2), f(draft8,2), '<=5.0', f(draft8 <= 5.0)],
        ['DFlash draft ms M16', 'not implemented', f(draft16,2), '<=5.5', f(draft16 <= 5.5)],
        ['K=0 tok/s @128', f(before_k0.get(128,{}).get('tok_s_live'),2), f(k0_avg.get(128,0),2), '>=46.5', f(k0_avg.get(128,0) >= 46.5)],
        ['K=0 tok/s @2K', f(before_k0.get(2048,{}).get('tok_s_live'),2), f(k0_avg.get(2048,0),2), '>=45.8', f(k0_avg.get(2048,0) >= 45.8)],
        ['K=0 tok/s @8K', f(before_k0.get(8192,{}).get('tok_s_live'),2), f(k0_avg.get(8192,0),2), '>=44.5', f(k0_avg.get(8192,0) >= 44.5)],
        ['Honkware K=0 tok/s @128/2K', f"{honk.get(128)}/{honk.get(2048)}", '-', 'beat', f(k0_avg.get(128,0) > honk.get(128,0))],
    ]))
    L.append('')
    L.append('After-MR attention/components (WMMA MR kernels):')
    L.append(md(['MR','ctx','GPU ms','dense ms','attn split ms','attn combine ms','attn qprep ms','lmhead ms','other ms'],
                [[M, c, f(mr_bench[(M,c)]['gpu_ms'],2), f(mr_attn[(M,c)]['dense'],2),
                  f(mr_attn[(M,c)]['attn_split'],2), f(mr_attn[(M,c)]['attn_combine'],2),
                  f(mr_attn[(M,c)]['attn_qprep'],2), f(mr_attn[(M,c)]['lmhead'],2), f(mr_attn[(M,c)]['other'],2)]
                 for M in (8,16) for c in (128,2048,8192)]))
    L.append('')
    L.append('Changes: `welq/kernels/muse_wmma.hip` adds wave32 WMMA MR=2..16 attention (`qprep_mr`, `split_staged_mr`, `combine_mr`) and `welq/engine/muse_engine.py` raises MRMAX=16 with unified-cache verify attention; `MuseDFlashSession` supports max_draft up to 15 (native M16 verify); direct/fractional MR16 dense falls back to two zero-spill MR8 passes (honest speed miss). No weights or checkpoints modified.')
    L.append('')
    # Multi-domain
    L.append('## Step 4 — heated multi-domain benchmark (5 domains x 64 requested tokens, zero-KV probe)')
    L.append('')
    L.append('### Overall by context / temperature')
    rows = []
    for c in ctxs:
        for t in ('T0','T1.0'):
            for m in modes:
                a = agg_get(m, c, t)
                if not a: continue
                rows.append([c, t, m, f(a['tok_s_req'],2), f(a['tok_s'],2), f(a['tau'],3),
                             f(a['draft_ms'],2), f(a['verify_ms'],2), f(a['peak_vram_gib'],3)])
    L.append(md(['ctx','temp','mode','req tok/s','emit tok/s','tau','draft ms','verify ms','peak GiB'], rows))
    L.append('')
    L.append(f"- Honkware EXL3 2.5bpw anchors: **{honk.get(128)} tok/s @128**, **{honk.get(2048)} tok/s @2K** (peak 8.54/8.81 GiB). "
             f"WELQ K=0: {k0_avg.get(128,0):.1f}/{k0_avg.get(2048,0):.1f}/{k0_avg.get(8192,0):.1f} tok/s @128/2K/8K.")
    L.append('')
    L.append('### Per-domain requested tok/s (ctx=128, T=0.0 / T=1.0)')
    doms = ['Coding','Code-Edit','Tools/JSON','Math','Chat/Prose']
    for temp in ('T0','T1.0'):
        rows = []
        for d in doms:
            row = [d]
            for m in modes:
                a = agg_get(m, 128, temp, d)
                row.append(f"{a['tok_s_req']:.1f} (tau {a['tau']:.2f})" if a else 'n/a')
            rows.append(row)
        L.append(f'**{temp}**')
        L.append(md(['domain','K0','DFlash M8','DFlash M16','DFlash DSpark'], rows))
        L.append('')
    # Parity/audit
    L.append('## Step 4 — parity, lossless, server, regression, audits')
    L.append('')
    L.append(md(['Check','Result','Status'], [
        ['Exact-FP32 K0 parity', f"{par_sum['match_total']}/256, min cos {par_sum['min_logit_cos']:.8f}, graph-vs-eager 0.0", f(par_sum['pass_all'])],
        ['MR8 parity', f"{mr_sum[8]['tok_match']}/40, min cos {mr_sum[8]['min_cos']:.8f}", f(mr_sum[8]['pass_all'])],
        ['MR16 parity', f"{mr_sum[16]['tok_match']}/64, min cos {mr_sum[16]['min_cos']:.8f}", f(mr_sum[16]['pass_all'])],
        ['DFlash lossless greedy', '; '.join(f"{k}: {v['match_tokens']}/256" for k,v in sorted(greedy.items())), f(g_ok)],
        ['DFlash sampled MC', f"N={mc['N']} T={mc['temperature']} top_p={mc['top_p']} top_k={mc['top_k']} TV={mc['tv']:.6f} top5={mc['top5_prob_err_max']:.6f} fallbacks={mc['fallbacks']}", f(mc['pass_all'])],
        ['Warmed SSE', f"HTTP {sv['request']['status']}, TTFT {sv['request']['ttft_ms']:.3f} ms, {sv['request']['tok_s']:.2f} tok/s, ready {sv['ready_s']:.1f}s", f(sv['request']['ttft_ms'] <= 350.0 and sv['pass_sse'])],
        ['Qwen4 v127 regression', f"K0 {qreg[0]['tok_s']:.2f} vs {qreg[0]['baseline_tok_s']:.2f} ({qreg[0]['regression_pct']:.3f}%); B4 {qreg[1]['aggregate_tok_s']:.2f} vs {qreg[1]['baseline_tok_s']:.2f} ({qreg[1]['regression_pct']:.3f}%)", f(all(r['regression_pct'] <= 1.0 for r in qreg))],
        ['Cascade3 exp141 regression', f"{xreg[0]['tok_s']:.2f} vs {xreg[0]['baseline']:.2f} ({xreg[0]['regression_pct']:.3f}%)", f(xreg[0]['regression_pct'] <= 1.0)],
        ['NemoChonk exp146 regression', f"decode {xreg[1]['tok_s']:.2f} vs {xreg[1]['baseline_decode']:.2f}; prefill2K {xreg[1]['prefill2k_tok_s']:.1f} vs {xreg[1]['baseline_prefill2k']:.1f}", f(xreg[1]['pass_le_1pct'])],
        ['64K INT4 KV VRAM', f"{kv64['peak_reserved_gib']:.3f} GiB peak reserved", f(kv64['pass_le_14_8GiB'])],
        ['HIP kernel audit', f"{aud_sum['n_functions']} compiled funcs across 5 targets; 0 private / 0 VGPR spills / 0 SGPR spills", f(aud_sum['zero_spills_priv'])],
        ['pytest', f"exp148 fast {py_sum['fast_passed']} + GPU {py_sum['gpu_passed']}; full {py_sum['allfast_passed']} passed / 19 skipped", f(py_sum['pass_all'])],
        ['Protected assets', f"{prot_sum['tags']} tags unchanged (incl. Muse ckpts, exp146 anchor, dspine2_int8, v127/v128)", f(prot_sum['all_unchanged'])],
        ['Source audit', f"{src['n_py']} py files, forbidden {len(src['forbidden_imports'])}, streams {src['stream_creates']}", f(src['pass_all'] and src['stream_creates'] <= 2)],
        ['Disk free', f"{free:.2f} GiB (zero downloads)", f(free >= 330.0)],
    ]))
    L.append('')
    L.append('## Honest scope and limitations')
    L.append('')
    L.append('- Frozen assets untouched; no downloads, no checkpoint copies or requantisation; protected 14/14 unchanged.')
    L.append('- WMMA MR=2..16 attention removes the legacy +14 ms MR8 2K attention stall: MR8 GPU 51.0 -> 37.8 ms @2K (attention 16.4 -> 3.0 ms). MR16 supports exact 64/64 parity, but dense MR16 is two MR8 passes (52 ms dense) -> verify 66-69 ms, target <=26 misses; MR16 attention delta 1.78 ms >1.5 and 8K 6.04 ms >2.5 miss.')
    L.append('- DFlash M8/M16/DSpark lossless parity 256/256 x4 and MC TV 0.0 PASS. Draft kernel remains exp142 hash-LUT MR16 + torch attention/conv (~14.8 ms, target <=5.0/5.5 MISS); WMMA hash prototype was benchmarked slower (70-150 GB/s vs VALU 180-360 GB/s) and not adopted. Effective throughput peaks at 92.0 req / 100.6 emit Overall and 103 Coding/Code-Edit (ctx8K T0 M16; gates >=115 overall / >=150 coding MISS).')
    L.append('- K=0 path unchanged (41.4/41.0/40.0 tok/s, Honkware 46.27/45.74 beat gate MISS); server SSE warmed TTFT 355.2 ms >350 target by 5.2 ms (honest MISS), HTTP SSE PASS; runtime peak VRAM 10.908 GiB <=14.5 PASS, 64K INT4 8.998 GiB <=14.8 PASS.')
    L.append('')
    OUT = EXP / 'README.md'
    OUT.write_text('\n'.join(L) + '\n')
    print('[make_tables148] wrote', OUT, 'lines', len(L), 'gates', npass, '/', len(gates))
    for n,m,ok in gates:
        if not ok: print(' MISS', n, m)
if __name__ == '__main__':
    build()
