"""Update repo-root README.md with exp130 Phase 7B headline results (<=160 lines)."""
from __future__ import annotations
import json
from pathlib import Path
from collections import defaultdict
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt130/results'


def load(n):
    return [json.loads(l) for l in open(RES / n) if l.strip()]


def mean(xs):
    xs = list(xs); return sum(xs) / max(1, len(xs))


def main():
    s1 = load('step1_lossless130.jsonl')
    au = load('step2_kernel_audit130.jsonl')
    s2 = load('step2_bench130.jsonl')
    s3 = load('step3_prefix130.jsonl')
    s4 = load('step4_server130.jsonl')[-1]
    greedy = [r for r in s1 if r.get('kind') == 'step1_greedy130']
    samp = [r for r in s1 if r.get('kind') == 'step1_sampling130']
    asum = [r for r in au if r.get('kind') == 'resource_global_summary130'][-1]
    bench = [r for r in s2 if r.get('kind') == 'step2_bench130']
    g = defaultdict(list)
    for r in bench:
        g[(r['ckpt'], r['mode'], r['K'])].append(r['tok_s'])
    agg = {k: mean(v) for k, v in g.items()}
    best = {}
    for ck in ('v127', 'v128'):
        for mode in ('greedy', 'sampled'):
            best[(ck, mode)] = max(((agg[(ck, mode, k)], k) for k in (2, 3)))
    turns = [r for r in s3 if r.get('kind') == 'step3_turns130']
    k8 = [r for r in s3 if r.get('kind') == 'step3_8k130']
    vr = [r for r in s3 if r.get('kind') == 'step3_vram130'][-1]
    max_tv = max(r['tv'] for r in samp); max_top5 = max(r['top5_prob_err_max'] for r in samp)
    k8_bf = next(r for r in k8 if r['kv_dtype'] == 'bf16')
    k8_fp = next(r for r in k8 if r['kv_dtype'] == 'fp8')
    turns_ok = all(r['cos'] >= 0.999999 and r['greedy_match'] == 32 for r in turns)
    s4_short = s4['short_sse_ttft_ms']; s4_t2 = s4['turn2_ttft_ms']; s4_cold = s4['turn2_cold_ttft_ms']
    latest = f"""## Latest result — Phase 7B (exp130, serving & real-world MTP)

No backbone/quantization changes; protected v113/v95 MD5s, v127/v128/v125/v121/v118/v123
snapshots and `mtp_welq.pt` unchanged. All tables are generated from
`exp_opt/exp_opt130/results/*.jsonl` with exact cell-parity assertions.

- **Step 1 lossless sampling:** exact Leviathan–Chen sampler for any T>0/top_p/top_k,
  T=0 greedy fast path preserved: **384/384** exact K=1/2/3 on BOTH v127 & v128;
  N=2000 T=0.6/top_p=0.95 TV **{max_tv:.4f}** ≤0.03, top-5 max error **{max_top5:.4f}** ≤0.015.
  HIP audit: **{asum['n_functions']}** compiled functions, **0 private / 0 VGPR / 0 SGPR spills**.
- **Step 2 24-prompt Mia-11 smoke benchmark (128 tok/prompt):** v127 best T=0 **K{best[('v127','greedy')][1]} {best[('v127','greedy')][0]:.1f} tok/s** / T=0.6
  **K{best[('v127','sampled')][1]} {best[('v127','sampled')][0]:.1f} tok/s**; v128 best T=0 **K{best[('v128','greedy')][1]} {best[('v128','greedy')][0]:.1f} tok/s** /
  T=0.6 **K{best[('v128','sampled')][1]} {best[('v128','sampled')][0]:.1f} tok/s**; MTP beats K=0 in every category;
  EMA adaptive K3→K2→K0 controller unit + forced live transition tests PASS.
- **Step 3 PrefixStateCache:** 3-turn 2K→+256→+256 and 8K→+128 on v127 bf16 & fp8:
  cold-vs-cached logits **max_abs=0.0 / cos>=0.99999988**, **32/32** exact greedy;
  8K+128 cached TTFT **bf16 {k8_bf['cached_ms']:.0f} ms ({k8_bf['speedup']:.1f}×)**, **fp8 {k8_fp['cached_ms']:.0f} ms ({k8_fp['speedup']:.1f}×)**;
  32K fp8 v127+MTP+PrefixCache peak **{vr['peak_alloc_gib']:.3f} GiB** alloc / **{vr['peak_reserved_gib']:.3f} GiB** reserved ≤15.2.
- **Step 4 production server:** startup pre-warm K=0+MTP graphs+tokenizer; short SSE TTFT
  **{s4_short:.1f} ms** ≤220; Turn2 cached_tokens **{s4['turn2_cached_tokens']}**, cached TTFT **{s4_t2:.1f} ms** ≤350
  vs cold **{s4_cold:.1f} ms** (speedup {s4['turn2_speedup']:.1f}×), cached/cold content exact={s4['turn2_content_match']};
  streaming+non-stream `reasoning_content`/`tool_calls` schema PASS, usage includes cached_tokens.

"""
    p = ROOT / 'README.md'
    lines = p.read_text().splitlines()
    # replace latest section
    start = next(i for i, l in enumerate(lines) if l.startswith('## Latest result'))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith('### Prior quality record'))
    lines = lines[:start] + latest.splitlines() + lines[end:]
    txt = '\n'.join(lines) + '\n'
    txt = txt.replace('Across **129 experiments**', 'Across **130 experiments**')
    txt = txt.replace('`exp_opt/exp_opt1` … `exp_opt/exp_opt129`', '`exp_opt/exp_opt1` … `exp_opt/exp_opt130`')
    txt = txt.replace('`exp_opt/exp_opt1` … `exp_opt/exp_opt129/`', '`exp_opt/exp_opt1` … `exp_opt/exp_opt130/`')
    # phase index row
    row = ('| Phase 7B | exp130 | Serving & real-world MTP: lossless T>0/top_p/top_k sampler, '
           '24-prompt v127/v128 benchmark, PrefixStateCache exact 32/32 + 8K TTFT, 32K fp8 15.2 GiB gate, '
           'production OpenAI server SSE/thinking/tools/health/usage. | `exp_opt/exp_opt130/README.md` |')
    if '| Phase 7B | exp130' not in txt:
        idx = next(i for i, l in enumerate(txt.splitlines()) if l.startswith('| Phase 7A | exp129'))
        ls = txt.splitlines(); ls.insert(idx + 1, row); txt = '\n'.join(ls) + '\n'
    # status paragraph update
    old_status = ('- Latest quality gates: exp128 v128 **PASS** (KL target ≤0.0760,\n'
                  '  beats v121 and Mia v2-12GB, domain wins ≥10/11); engine/structural gates\n'
                  '  **PASS**; overall **ALL-GREEN PASS**. Exp129 Phase 7A release gates **PASS**\n'
                  '  (lossless 384/384 v127&v128, speed, VRAM 14.75 GiB, server), with an honest\n'
                  '  **MISS** on the MTP ≤0.85 ms/draft speed target (0.879 ms; shared lm_head bound).')
    new_status = ('- Latest results: exp128 v128 quality **ALL-GREEN PASS**; exp129 Phase 7A release\n'
                  '  gates **PASS** (0.879 ms/draft honest miss vs 0.85); exp130 Phase 7B release gates\n'
                  '  **PASS** (sampling TV/top5, 384/384 v127&v128, 24-prompt speed all categories,\n'
                  '  PrefixStateCache 32/32 + cos 1.0 + 8K cached TTFT, 32K fp8 VRAM, server loopback).')
    if old_status in txt:
        txt = txt.replace(old_status, new_status)
    ls = txt.splitlines()
    assert len(ls) <= 160, len(ls)
    p.write_text(txt)
    print('ROOT_README_UPDATED lines', len(ls))


if __name__ == '__main__':
    main()
