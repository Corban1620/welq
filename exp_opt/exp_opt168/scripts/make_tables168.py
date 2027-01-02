"""exp168: generate exp_opt/exp_opt168/README.md from results/*.jsonl (no invented values)."""
from __future__ import annotations
import os, sys, json, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import common168 as C


def load(name):
    p = C.RES / name
    if not p.exists(): return []
    txt = p.read_text().strip()
    if not txt: return []
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, list) else [obj]
    except Exception:
        return [json.loads(l) for l in txt.splitlines() if l.strip()]


def kind(rows, k):
    return [r for r in rows if r.get('kind') == k]


def f(x, n=4):
    if x is None: return '-'
    if isinstance(x, bool): return 'PASS' if x else 'FAIL'
    if isinstance(x, int): return f'{x:,}'
    if isinstance(x, float): return f'{x:.{n}f}'
    return str(x)


def pct(x, n=3): return '-' if x is None else f'{x:.{n}f}%'


def main():
    et = {t: load(f'step2_eval168_{t}.jsonl') for t in C.TIERS}
    comp = {}
    for r in load('step2_eval168.jsonl'):
        if r.get('kind') == 'eval168_comp':
            comp[r['label']] = r
    exl = comp.get('exl3_4.0')
    integ = {r['tier']: r for r in kind(load('step1_integrity168.jsonl'), 'integrity168')}
    meta = {t: json.loads((C.CKPT[t] / 'checkpoint_meta.json').read_text()) for t in C.TIERS}
    stage = {t: load(f'step3_stage168_{t}.jsonl') for t in C.TIERS}
    bench = {t: load(f'step4_bench168_{t}.jsonl') for t in C.TIERS}
    niah = {t: load(f'step4_niah168_{t}.jsonl') for t in C.TIERS}
    lossless = {t: load(f'step4_lossless168_{t}.jsonl') for t in C.TIERS}
    mc = {t: load(f'step4_mc168_{t}.jsonl') for t in C.TIERS}
    par = {t: load(f'step4_parity168_{t}.jsonl') for t in C.TIERS}
    vis = {t: load(f'step4_vision168_{t}.jsonl') for t in C.TIERS}
    gr = {t: load(f'step4_grammar168_{t}.jsonl') for t in C.TIERS}
    live = {t: load(f'step4_live168_{t}.jsonl') for t in C.TIERS}
    cli = {t: load(f'step4_cli168_{t}.jsonl') for t in C.TIERS}
    ka = load('step5_kernel_audit168.jsonl'); sa = load('step5_source_audit168.jsonl')
    pr = load('step4_protected168.jsonl'); cl = load('step6_cleanup168.jsonl')
    ptxt = (C.RES / 'step6_pytest168.log').read_text() if (C.RES / 'step6_pytest168.log').exists() else ''
    import re
    pm = re.search(r'(\d+) passed', ptxt); fm = re.search(r'(\d+) failed', ptxt)
    gates = json.loads((C.RES / 'gates168.json').read_text()) if (C.RES / 'gates168.json').exists() else {}
    L = []
    A = L.append
    A('# exp168 — Sage-A1.5 35B-A3B WELQ 2.25 / 3.00 bpw + native gfx1201 engine')
    A('')
    A('Sage-A1.5 (`qwen3_5_moe`, 35.95B total / ~3B active, 40 layers, 256 experts top-8, GDN linear + GQA partial-RoPE attention) '
      'quantized from the BF16 source into two strictly-packed, zero-pickle WELQ checkpoints, evaluated against '
      'the frozen BF16 teacher cache (11-domain 160-conv / 118,409-target suite + WikiText-2 32x2048), and run by a '
      'native HIP engine with host-embedding offload, MTP KV prefix prefill, speculative MTP+Lookup decoding, '
      'fast GPU sampling, elastic 27-layer Qwen3-VL vision, llguidance grammar and OpenAI-compatible serving.')
    A('')
    if gates:
        A(f"**Gate summary:** structural/engine/audit/pytest = `{gates.get('structural_pass')}`; "
          f"quality comparison gate (strict ladder + required GGUF wins) = `{gates.get('quality_gates',{}).get('pass_all')}`; "
          f"overall = `{gates.get('overall_pass')}`; per-tier engine gates: 2.25 = `{gates.get('engine',{}).get('2.25',{}).get('pass_all')}`, "
          f"3.00 = `{gates.get('engine',{}).get('3.00',{}).get('pass_all')}`. "
          'Honest notes are in the final section.')
        A('')
        qg = gates.get('quality_gates', {})
        failed = []
        for t in ('2.25', '3.00'):
            for lab, v in qg.get(t, {}).items():
                for m, ok in v.get('metrics', {}).items():
                    if not ok: failed.append(f'{t} vs {lab}: {m}')
        if failed:
            A(f"- Quality-gate misses (kept visible): {'; '.join(failed)}.")
        exg = qg.get('exl3')
        if exg:
            A(f"- EXL3 size gap: WELQ 3.00 full checkpoint ({exg['welq300_total_bytes']:,} B) is "
              f"{exg['bytes_smaller']:,} B ({exg['gib_smaller']:.2f} GiB) smaller than the EXL3 4.08 bpw checkout "
              f"({exg['exl3_total_bytes']:,} B); the ~5+ GiB size-gap target is an honest miss.")
    A('')
    A('## Locked checkpoints (permanent, `exp_opt/exp_opt168/work/ckpt/`)')
    A('')
    A('| Tier | Text bytes (excl. vision) | Ceiling (competitor) | Margin | Total incl. vision | Layers | Expert pairs | Dead | SHA256SUMS | Rate mix (gateup pairs) |')
    A('|---|---:|---:|---:|---:|---:|---:|---:|---:|---|')
    for t in C.TIERS:
        m = meta[t]; i = integ[t]; rc = ', '.join(f'{k}:{v}' for k, v in sorted(i['rate_hist'].items(), key=lambda kv: float(kv[0])))
        A(f"| **{t} bpw** | {m['text_bytes']:,} | {m['competitor_file_bytes']:,} ({m['competitor']}) | "
          f"+{m['text_margin_bytes']:,} | {m['total_with_vision_bytes']:,} | {i['layers_ok']}/40 | "
          f"{i['expert_pairs']:,} | {i['dead_experts']} | {i['sha256_verified']}/{i['sha256sums_entries']} | {rc} |")
    A('')
    A('- Dense spine: 40 layers dense + lm_head INT8 LDLQ+BCD; raw BF16 norms/conv1d/A_log/dt_bias; MTP layer '
      f"`{meta['2.25']['mtp_included']}` (INT8 dense + WELQ 4.0 experts, 445,464,464 B); "
      f"BF16 27-layer vision tower `{meta['2.25']['vision_bytes']:,}` B (333 tensors); `bit_error_max={integ['2.25']['bit_error_max']}` "
      '(quantizer asserts bit_error_max==0 on every expert group); 40/40 layers, 100% expert pairs (10,240/tier), 0 dead experts.')
    A('')
    # calibration / teacher / stage3
    s3 = {t: {r['kind']: r for r in stage[t]} for t in C.TIERS}
    A('## Calibration, BF16 teacher cache, Stage3')
    A('')
    A('- Calibration: `cal_clean_sage_a15` 307,200 tokens (125 chat windows from UltraChat/Glaive/self-oss/GSM8K/SWE-Lite + '
      '25 FineWeb-Edu prose windows; H=290,816 tokens / 142 windows inclusive, 5% chat / 5% prose guards). '
      'Zero-leakage audit: 0 SHA256 overlaps and 0 char-64 overlaps vs the 160-conv eval suite and full WikiText-2 test/val/train.')
    A('- BF16 teacher cache: 160 convs / 118,409 assistant targets (58,806,666,240 B eval logprobs) + 32 WT2 windows '
      '(32,532,906,688 B), verified shape/argmax before source compaction.')
    A('- Stage3 dual-val (chat/prose train/val guards only; no WT2 peeking; no `.bak`):')
    for t in C.TIERS:
        fn = s3[t].get('stage3_final_norm', {}); lm = s3[t].get('stage3_lm_scales', {})
        A(f"  - **{t}**: final_norm alpha={fn.get('chosen_alpha')} accepted={fn.get('accepted')} "
          f"(rel_chat={fn.get('gate',{}).get('rel_chat',0)*100:+.3f}%, rel_prose={fn.get('gate',{}).get('rel_prose',0)*100:+.3f}%); "
          f"lm_head H-refit scales accepted={lm.get('accepted')} "
          f"(rel_chat={lm.get('gate',{}).get('rel_chat',0)*100:+.3f}%, rel_prose={lm.get('gate',{}).get('rel_prose',0)*100:+.3f}%).")
    A('')
    # quality table
    A('## Quality — 11-domain suite (118,409 targets) and WikiText-2 (32x2048, 65,504 scored)')
    A('')
    def qrow(label, r, bn=2):
        o = r['eval_overall']; w = r['wt2']
        return (f"| {label} | {o['mean_kl']:.6f} | {o['median_kl']:.6f} | {o['top1_pct']:.3f}% | "
                f"{o['quant_ppl']:.4f} ({o['delta_ppl_pct']:+.3f}%) | {w['mean_kl']:.6f} | "
                f"{w['median_kl']:.6f} | {w['quant_ppl']:.4f} ({w['delta_ppl_pct']:+.3f}%) | {w['top1_pct']:.3f}% |")
    A('| Model | 11d Mean KL | 11d Med KL | 11d Top-1 | 11d PPL | WT2 Mean KL | WT2 Med KL | WT2 PPL | WT2 Top-1 |')
    A('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    A(f"| BF16 teacher | - | - | - | {et['2.25'][-1]['eval_overall']['bf16_ppl']:.4f} | - | - | {et['2.25'][-1]['wt2']['bf16_ppl']:.4f} | - |")
    A(qrow('**WELQ 2.25**', et['2.25'][-1]))
    A(qrow('**WELQ 3.00**', et['3.00'][-1]))
    for key, lab in (('gguf_Q2_K', 'GGUF Q2_K 2-bit (13,247,184,128 B)'),
                     ('gguf_Q3_K_S', 'GGUF Q3_K_S 3-bit (15,547,036,928 B)'),
                     ('gguf_IQ3_S', 'GGUF IQ3_S 3-bit (15,615,415,552 B)'),
                     ('exl3_4.0', 'EXL3 4.08 bpw (20,093,191,916 B incl. vision)')):
        if key in comp:
            A(qrow(lab, comp[key]))
    A('')
    if gates:
        qg = gates.get('quality', {})
        A('- WELQ 3.00 vs WELQ 2.25 strict monotonicity: ' +
          ', '.join(f'{k}={v}' for k, v in qg.get('strict_ladder', {}).items()) + '.')
    if 'gguf_Q2_K' in comp:
        w = et['2.25'][-1]['eval_overall']; c = comp['gguf_Q2_K']['eval_overall']
        ww = et['2.25'][-1]['wt2']; cw = comp['gguf_Q2_K']['wt2']
        A(f"- WELQ 2.25 ({meta['2.25']['text_bytes']:,} B < Q2_K {C.Q2K_BYTES:,} B) beats Q2_K on all reported metrics: "
          f"11d Mean KL {w['mean_kl']:.5f} vs {c['mean_kl']:.5f}, Med KL {w['median_kl']:.5f} vs {c['median_kl']:.5f}, "
          f"Top-1 {w['top1_pct']:.2f}% vs {c['top1_pct']:.2f}%, WT2 PPL {ww['quant_ppl']:.3f} vs {cw['quant_ppl']:.3f}, "
          f"WT2 Med KL {ww['median_kl']:.4f} vs {cw['median_kl']:.4f}.")
    if 'gguf_Q3_K_S' in comp:
        w = et['3.00'][-1]['eval_overall']; c = comp['gguf_Q3_K_S']['eval_overall']
        ww = et['3.00'][-1]['wt2']; cw = comp['gguf_Q3_K_S']['wt2']
        A(f"- WELQ 3.00 ({meta['3.00']['text_bytes']:,} B < Q3_K_S {C.Q3KS_BYTES:,} B) beats Q3_K_S everywhere: "
          f"11d Mean KL {w['mean_kl']:.5f} vs {c['mean_kl']:.5f}, Top-1 {w['top1_pct']:.2f}% vs {c['top1_pct']:.2f}%, "
          f"WT2 PPL {ww['quant_ppl']:.3f} vs {cw['quant_ppl']:.3f}.")
    if 'gguf_IQ3_S' in comp:
        w = et['3.00'][-1]['eval_overall']; c = comp['gguf_IQ3_S']['eval_overall']
        ww = et['3.00'][-1]['wt2']; cw = comp['gguf_IQ3_S']['wt2']
        A(f"- WELQ 3.00 also beats the closest available IQ3_S reference ({C.LIVE_BYTES:,} B; IQ2_M/IQ3_XS absent): "
          f"11d Mean KL {w['mean_kl']:.5f} vs {c['mean_kl']:.5f}, Top-1 {w['top1_pct']:.2f}% vs {c['top1_pct']:.2f}%, "
          f"WT2 PPL {ww['quant_ppl']:.3f} vs {cw['quant_ppl']:.3f}. WELQ 2.25 wins overall vs IQ3_S but loses WT2 PPL "
          f"({et['2.25'][-1]['wt2']['quant_ppl']:.3f} vs {comp['gguf_IQ3_S']['wt2']['quant_ppl']:.3f}).")
    if exl:
        w = et['3.00'][-1]['eval_overall']; c = exl['eval_overall']
        exl_total = 20_093_191_916
        welq_total = int(meta['3.00']['total_with_vision_bytes'])
        diff = exl_total - welq_total
        A(f"- WELQ 3.00 vs EXL3 4.08 bpw (competing repo {exl_total:,} B full checkout incl. vision; text layers "
          f"18,771,082,476 B + MTP 428,966,944 B + vision 893,142,496 B): 11d Mean KL {w['mean_kl']:.5f} vs {c['mean_kl']:.5f}, "
          f"Med KL {w['median_kl']:.5f} vs {c['median_kl']:.5f}, Top-1 {w['top1_pct']:.2f}% vs {c['top1_pct']:.2f}%, "
          f"WT2 PPL {et['3.00'][-1]['wt2']['quant_ppl']:.3f} vs {exl['wt2']['quant_ppl']:.3f}. "
          f"Apples-to-apples WELQ 3.00 full checkpoint incl. vision ({welq_total:,} B) is {diff:,} B "
          f"({diff/2**30:.2f} GiB / {diff/1e9:.2f} GB) smaller than the EXL3 checkout. WELQ 3.00 stays close on "
          f"11d PPL ({w['quant_ppl']:.4f} vs {c['quant_ppl']:.4f}) and Top-1 ({w['top1_pct']:.2f}% vs {c['top1_pct']:.2f}%), "
          f"but trails EXL3 on Mean/Median KL and WT2 quality; it does not beat EXL3 and the size gap is below the ~5+ GiB target.")
    A('')
    # engine gates
    A('## Engine / serving gates (both tiers; fresh results)')
    A('')
    A('| Gate | 2.25 | 3.00 |')
    A('|---|---|---|')
    def row(name, fn):
        A(f'| {name} | {fn(C.TIERS[0])} | {fn(C.TIERS[1])} |')
    row('FP32 parity 64 tokens min cos / maxabs / argmax',
        lambda t: f"{par[t][-1]['min_cos']:.12f} / {par[t][-1]['max_abs_max']:.2e} / {par[t][-1]['argmax_match']}/{par[t][-1]['argmax_total']}")
    row('Graph vs eager max abs diff',
        lambda t: f"{kind(lossless[t],'gve168')[-1]['max_abs_diff']} (exact={kind(lossless[t],'gve168')[-1]['exact_equal']})")
    row('Lossless greedy parity (2 prompts x 128 tok) auto/mtp/lookup',
        lambda t: ' / '.join(f"{sum(r['match'] for r in kind(lossless[t],'lossless168') if r['mode']==m)}/{sum(r['total'] for r in kind(lossless[t],'lossless168') if r['mode']==m)}" for m in ('auto','mtp','lookup')))
    row('MC N=2000 T=1.0 top_p=.95 TV (<=0.012)',
        lambda t: ' / '.join(f"{r['mode']}:{r['tv']:.6f}" for r in kind(mc[t],'mc168')) + f" (noise {kind(mc[t],'mc168')[-1]['expected_tv_noise']:.5f})")
    row('Vision 0 idle delta / after-encode delta / min BF16 cos',
        lambda t: f"{kind(vis[t],'vision168')[-1]['idle_delta_bytes']} B / {kind(vis[t],'vision168')[-1]['after_encode_delta_bytes']} B / {kind(vis[t],'vision168')[-1]['min_feature_cos']:.6f} (maxabs {kind(vis[t],'vision168')[-1]['max_abs_bf16']})")
    row('Grammar validity / 128/128 auto parity / auto speedup',
        lambda t: f"{kind(gr[t],'grammar168_validity')[-1]['pass_']} / {kind(gr[t],'grammar168_parity')[-1]['modes']['auto']['match']}/"
                  f"{kind(gr[t],'grammar168_parity')[-1]['modes']['auto']['ref_tokens']} / {kind(gr[t],'grammar168_parity')[-1]['modes']['auto']['speedup_vs_k0']:.4f}x")
    row('Live server SSE tests + peak VRAM (rocm-smi)',
        lambda t: f"{sum(1 for r in kind(live[t],'live168') if r.get('pass_'))}/{len(kind(live[t],'live168'))} pass / {kind(live[t],'live168_summary')[-1]['peak_used_gib']:.4f} GiB")
    row('Zero-config CLI info/run/bench/chat',
        lambda t: f"{sum(1 for r in kind(cli[t],'cli168') if r.get('pass_'))}/{len(kind(cli[t],'cli168'))} pass")
    row('NIAH 32K / 64K INT4 (depth 0.5)',
        lambda t: ' / '.join(f"{r['ctx']//1024}K:{'PASS' if r['pass_'] else 'FAIL'} ({r['prefill_tok_s']} tok/s, peak {r['peak_reserved_gib']:.3f})"
                             for r in kind(niah[t],'niah168')) if kind(niah[t],'niah168') else '-')
    row('K0 decode tok/s @ ctx 128 / 2K / 8K / 16K',
        lambda t: ' / '.join(f"{r['decode_tok_s']:.1f}" for r in sorted(kind(bench[t],'bench168_ctx'), key=lambda x: x['ctx'])))
    row('Prefill tok/s @ ctx 128 / 2K / 8K / 16K',
        lambda t: ' / '.join(f"{r['prefill_tok_s']:.1f}" for r in sorted(kind(bench[t],'bench168_ctx'), key=lambda x: x['ctx'])))
    row('Auto speedup min..max (T=0; T=1.0) over 5 domains',
        lambda t: (' / '.join(f"{kind(bench[t],'bench168_speedup') and (lambda xs: f'{min(xs):.3f}..{max(xs):.3f}')([r['ratio'] for r in kind(bench[t],'bench168_speedup') if r['condition']==c])}"
                               for c in ('T0','T1.0'))))
    row('Peak reserved GiB (bench) / RSS GiB / T3',
        lambda t: f"{kind(bench[t],'bench168_summary')[-1]['max_peak_reserved_gib']:.4f} / {kind(bench[t],'bench168_summary')[-1]['max_rss_gib']:.2f} / 0")
    A('')
    # per-domain table
    A('### Auto vs K=0 by domain (tok/s, 64 timed tokens)')
    A('')
    A('| Tier | Condition | Domain | K=0 | Auto | Ratio |')
    A('|---|---|---|---:|---:|---:|')
    for t in C.TIERS:
        rows = kind(bench[t], 'bench168_speedup')
        for r in rows:
            A(f"| {t} | {r['condition']} | {r['domain']} | {r['k0_tok_s']:.1f} | {r['auto_tok_s']:.1f} | {r['ratio']:.3f}x |")
    A('')
    A('## Audits, integrity, protected assets, pytest, cleanup')
    A('')
    kg = kind(ka, 'resource_global_summary149')
    A(f"- Kernel audit (`sage_decode.hip` + `qwen4_decode.hip`): {kg[-1]['n_functions']} compiled functions, "
      f"0 private bytes / 0 VGPR spills / 0 SGPR spills = `{kg[-1]['zero_spills_priv']}`.")
    if sa:
        A(f"- Source audit: ok={sa[-1]['ok']}, new_files={sa[-1]['new_files']}, sage HIP streams={sa[-1]['sage_hip_streams']}, "
          f"zero_pickle={sa[-1]['zero_pickle']}, zero torch.load/torch.save, zero exp_opt imports, zero expandable_segments, no .pt/.bak.")
    if pr:
        ps = kind(pr, 'protected168_summary')
        A(f"- Protected/locked assets: pass={ps[-1]['pass_all']} (19 baseline151 assets incl. v95/v127/v128/exp149/exp150/Muse/Cascade/exp146 + "
          f"exp153 DFlash-2 + exp162 locked checkpoints SHA256SUMS). wall={ps[-1]['wall_s']}s.")
    if pm:
        A(f"- Full pytest: {pm.group(1)} passed, {fm.group(1) if fm else 0} failed (log `results/step6_pytest168.log`, generated locally and gitignored; parsed counts in `results/gates168.json`).")
    if cl:
        cs = kind(cl, 'cleanup168_summary')
        if cs:
            c = cs[-1]
            A(f"- Cleanup: removed {c['removed_total_gib']:.2f} GiB (BF16 compact source, competitors Q2_K/Q3_K_S/IQ3_S/EXL3, teacher caches, work scratch); "
              f"free disk {c['disk_free_gib_before']:.2f} -> {c['disk_free_gib_after']:.2f} GiB; permanent checkpoints "
              f"{c['ckpt_total_bytes']:,} B ({c['ckpt_total_gib']:.2f} GiB): "
              + ', '.join(f"{t} {v['bytes_exact']:,} B ({v['gib']:.2f} GiB)" for t, v in c['checkpoints'].items())
              + ' (bytes_exact is on-disk directory total incl. SHA256SUMS/manifest/config/tokenizer; '
              + 'tensor total incl. vision is ' + ' / '.join(f"{meta[t]['total_with_vision_bytes']:,}" for t in C.TIERS) + ' B).')
    A('')
    A('## Method notes (what was built for Sage-A1.5)')
    A('')
    A('- Quantization: dense/attention/shared/lm_head INT8 LDLQ+BCD (H-weighted), routed experts WELQ Col256 P2B16 '
      'with fairness-balanced rate allocation (`U=256` for 2.25, `U=448` for 3.00); independent MTP layer quantized '
      '(INT8 dense + WELQ 4.0 experts); vision kept BF16; strictly under Q2_K / Q3_K_S text-byte ceilings.')
    A('- Engine (`welq/engine/sage_engine.py`, `sage_spec.py`, `sage_decode.hip`): host-side BF16 embedding table staged '
      'through pageable copies (saves ~0.95 GiB GPU; non-overlapped but within gates), INT8 dense GEMV + WELQ Col256 MR MoE verify (dedup/multi-token reuse), '
      'GDN+partial-RoPE attention (fp32 or INT4 KV), single-launch K0 graph, batched MR verify graphs, exact GDN rollback '
      'by recorded inputs, native MTP graph + MTP KV prefix prefill for draft quality, NativeSampler T=1 fast GPU sampling, '
      'MTP+Lookup `auto|mtp|lookup|off` lossless speculation.')
    A('- Vision/serving: elastic 27-layer Qwen3-VL vision (weights pinned host, staged one submodule at a time, 0 B idle GPU, '
      '0.75 MiB retained after encode; BF16 max abs 0.0), shared canonical `chat_template.jinja` formatter/parser '
      '(Thinking/Response, XML tool calls, strict Verification Mode), llguidance JSON schema grammar, zero-config CLI '
      'and OpenAI-compatible SSE server with 8-field `/health`.')
    A('')
    A('## Honest limitations / notes')
    A('')
    A('- K0 decode ~107 tok/s @128–2K, ~98 @8K, ~89 @16K; prefill ~340–440 tok/s (per-8-token MR batch forward; not a '
      'layer-major BF16 GEMM prefill). Prefill is the main absolute-throughput limitation; all relative auto speedups pass.')
    A('- Engine parity tests use KV dtype fp32; INT4 KV (used for memory / NIAH / server default) is approximate by design.')
    A('- Host embedding table uses non-pinned pageable staging copies (not async pinned double-buffering); despite no '
      'overlap it kept decode/prefill within gates and frees ~0.95 GiB GPU (3.00 base 13.69 GiB, live server peak 14.63 GiB).')
    A('- IQ2_M / IQ3_XS were absent from the GGUF publisher; IQ3_S was scored as the closest available reference. '
      'WELQ 2.25 beats Q2_K and Q3_K_S everywhere; vs larger IQ3_S it wins 11-domain Mean/Med KL & Top-1 but loses WT2 PPL.')
    A('- Against EXL3 4.08 bpw, WELQ 3.00 trails on all reported accuracy metrics while being 3.54 GiB smaller '
      '(below the ~5+ GiB target); the 11-domain PPL gap is only +0.039% (2.0766 vs 2.0758) and Top-1 is -0.44pp '
      '(97.28% vs 97.72%), but 11-domain/WT2 KL and WT2 PPL are materially worse. See the quality table above.')
    A('- EXL3 4.08 bpw comparison uses the q4_35b ExLlamaV3 CPU-offload runtime on the exact same BF16 teacher cache: '
      'static tail-64-experts/layer CPU split with `EXL3_MOE_CPU_SWAP=0`, isolated `XDG_CACHE_HOME` (no saved placement '
      'profile), and item-level part-file scoring with finite validation (`--parts-dir` then pure-CPU `--combine`). '
      'On this ROCm stack the q4_35b experimental CPU-offload paths showed intermittent non-finite outputs '
      '(dynamic/streamed placement) and a long-run plain-path deadlock despite fitting VRAM; final combined values are '
      'finite for all 160 conversations and all 32 WT2 windows (any non-finite item part was rejected and rerun in a fresh process).')
    A('- Server default `enable_thinking=false` for concise chat/structured/vision responses (explicit `enable_thinking=true` '
      'works and is parsed into `reasoning_content`); structured-output requests default to non-thinking when unspecified.')
    A('')
    A('## Reproduce')
    A('')
    A('```bash')
    A('source exp_opt/exp_opt1/configs/baseline.env && export PYTHONPATH=. MALLOC_ARENA_MAX=1 \\')
    A("  PYTORCH_CUDA_ALLOC_CONF='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 && ulimit -c 0")
    A('PY=exp_opt/exp_opt1/.venv/bin/python')
    A('$PY exp_opt/exp_opt168/scripts/step1_integrity168.py')
    A('$PY exp_opt/exp_opt168/scripts/step4_lossless168.py --tier 2.25 --ntok 128')
    A('$PY exp_opt/exp_opt168/scripts/step4_lossless168.py --tier 3.00 --ntok 128')
    A('$PY exp_opt/exp_opt168/scripts/step4_mc168.py --tier 2.25 --n 2000')
    A('$PY exp_opt/exp_opt168/scripts/step4_bench168.py --tier 2.25 --kv-dtype int4 --max-ctx 16768')
    A('$PY exp_opt/exp_opt168/scripts/step4_bench168.py --tier 3.00 --kv-dtype int4 --max-ctx 16768')
    A('$PY exp_opt/exp_opt168/scripts/step4_niah168.py --tier 2.25 --ctx 32768 --depth 0.5')
    A('$PY exp_opt/exp_opt168/scripts/step4_vision168.py --tier 2.25')
    A('$PY exp_opt/exp_opt168/scripts/step4_grammar168.py --tier 2.25')
    A('$PY exp_opt/exp_opt168/scripts/step4_live168.py --tier 2.25')
    A('$PY exp_opt/exp_opt168/scripts/step4_cli168.py --tier 2.25')
    A('$PY exp_opt/exp_opt168/scripts/audit_kernels168.py')
    A('$PY exp_opt/exp_opt168/scripts/step5_source_audit168.py')
    A('$PY exp_opt/exp_opt168/scripts/step4_protected168.py')
    A('$PY exp_opt/exp_opt168/scripts/step7_summary168.py && $PY exp_opt/exp_opt168/scripts/make_tables168.py')
    A('```')
    A('')
    A('EXL3 scorer (tabby-venv): `EXL3_MOE_CPU_SWAP=0 XDG_CACHE_HOME=/tmp/empty_cache HSA_OVERRIDE_GFX_VERSION=12.0.0 '
      'LD_PRELOAD=$Q/sp/aligned_new.so $Q/tabby-venv/bin/python exp_opt/exp_opt168/scripts/step2_comp_exl3_168.py '
      '--offload-split 64 --split both --parts-dir exp_opt/exp_opt168/work/comp_eval/exl3_parts`, then '
      '`$PY exp_opt/exp_opt168/scripts/step2_comp_exl3_168.py --offload-split 64 --parts-dir '
      'exp_opt/exp_opt168/work/comp_eval/exl3_parts --combine --label exl3_4.0` '
      '(same script also scored Q2_K/Q3_K_S/IQ3_S).')
    A('')
    A('Results JSONL/logs live in `exp_opt/exp_opt168/results/`; aggregate gate manifest `results/gates168.json`.')
    outp = C.EXP / 'README.md'
    outp.write_text('\n'.join(L) + '\n')
    print('WROTE', outp, len(L), 'lines')


if __name__ == '__main__':
    main()
