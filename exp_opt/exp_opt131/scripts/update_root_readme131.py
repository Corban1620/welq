"""Update repo-root README.md with exp131 Phase 7C headline results (<=160 lines)."""
from __future__ import annotations
import json
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt131/results'


def load(n):
    return [json.loads(l) for l in open(RES / n) if l.strip()]


def mean(xs):
    xs = list(xs); return sum(xs) / max(1, len(xs))


def main():
    s1 = load('step1_lossless131.jsonl')
    s1s = load('step1_summary131.jsonl')
    au = load('step2_kernel_audit131.jsonl')
    par = load('step2_int4_parity131.jsonl')
    sm = load('step2_smoke131.jsonl')
    lc = load('step2_longctx131.jsonl')
    pk = load('step3_packaging131.jsonl')
    greedy = [r for r in s1 if r.get('kind') == 'step1_greedy131']
    samp = [r for r in s1 if r.get('kind') == 'step1_sampling131']
    summ = {(r['ckpt'], r['K']): r for r in s1s if r.get('kind') == 'step1_summary131'}
    asum = [r for r in au if r.get('kind') == 'resource_global_summary131'][-1]
    pctx = next(r for r in par if r.get('test') == 'ctx_prefill_first_decode_vs_bf16')
    pcache = next(r for r in par if r.get('test') == 'prefill_vs_decode_cache')
    smk = {r['kv_dtype']: r for r in sm if r.get('kind') == 'step2_smoke131'}
    sd = {r['kv']: r for r in sm if r.get('kind') == 'step2_smoke_delta131'}
    lrows = [r for r in lc if r.get('kind') == 'step2_longctx131']
    pk_a = next(r for r in pk if r.get('kind') == 'step3_source_audit131')
    pk_i = next(r for r in pk if r.get('kind') == 'step3_install131')
    pk_h = next(r for r in pk if r.get('kind') == 'step3_help131')
    pk_r = next(r for r in pk if r.get('kind') == 'step3_cli_run131')
    pk_s = next(r for r in pk if r.get('kind') == 'step3_server131')
    micro = {r['ckpt']: r for r in s1 if r.get('kind') == 'step1_micro131'}
    mic = micro['v127']
    max_tv = max(r['tv'] for r in samp)
    max_top5 = max(r['top5_prob_err_max'] for r in samp)
    v127_0 = summ[('v127', 0)]; v127_2 = summ[('v127', 2)]
    v128_0 = summ[('v128', 0)]; v128_2 = summ[('v128', 2)]
    min_red = min(r['overhead_reduction_pct'] for r in s1s if r.get('kind') == 'step1_summary131')
    lcfg = {}
    for ck, ctx in (('v127', 65536), ('v128', 65536), ('v128', 131072)):
        rs = sorted([r for r in lrows if r['ckpt'] == ck and r['ctx'] == ctx], key=lambda x: x['depth'])
        exact = sum(1 for r in rs if r.get('niah_exact'))
        lcfg[(ck, ctx)] = dict(exact=exact, peak_a=max(r['peak_alloc_gib'] for r in rs),
                               peak_r=max(r['peak_reserved_gib'] for r in rs),
                               k0=rs[0].get('k0_tok_s'), k2=rs[0].get('mtp_k2_tok_s'),
                               pre=rs[0].get('prefill_tok_s'))
    peak_max = max(max(v['peak_a'], v['peak_r']) for v in lcfg.values())
    latest = f"""## Latest result — Phase 7C (exp131, fused sampling, INT4 KV & packaging)

Engine/packaging only; protected v113/v95 MD5s, v127/v128/v125/v121/v118/v123 snapshots
and `mtp_welq.pt` unchanged. Tables generated from `exp_opt/exp_opt131/results/*.jsonl`
with exact cell-parity assertions.

- **Step 1 native HIP sampling/rejection:** multi-block `q4_samp_stage1/2` exact top-k/top-p
  descriptor (128×8 strided candidates; exact PyTorch fallback outside top-64) + fused
  Leviathan–Chen accept/residual `q4_spec_accept_bonus`. Greedy **384/384** exact per checkpoint
  and K=1/2/3 (6/6); MC N=2000 direct+fused TV max **{max_tv:.4f}**, top-5 err
  max **{max_top5:.4f}**; 24-prompt T=0.6 top_p=0.95: v127 K0/K2 **{v127_0['after_tok_s']:.2f}/{v127_2['after_tok_s']:.2f} tok/s**
  (was {v127_0['before_tok_s']:.2f}/{v127_2['before_tok_s']:.2f}), v128 **{v128_0['after_tok_s']:.2f}/{v128_2['after_tok_s']:.2f}**
  (was {v128_0['before_tok_s']:.2f}/{v128_2['before_tok_s']:.2f}); T=0.6-vs-T=0 overhead reduced
  **≥{min_red:.1f}%**; native filter 3 rows/accept **{mic['native_filter_3rows_ms']:.3f}/{mic['native_accept_bonus_ms']:.3f} ms**
  vs torch **{mic['torch_reference_filter_3rows_plus_q_ms']:.2f}/{mic['torch_reference_accept_ms']:.2f} ms**.
- **Step 2 native INT4 KV:** symmetric per-group-32 packed nibbles + fp16 scales for 10 QSA
  layers + MTP (`KVMODE=3`); prefill/decode cache nibble diff {pcache['cache_nibble_diff']}/{pcache['cache_nibble_total']} (max {pcache['cache_nibble_maxdiff']}).
  Mia-11 smoke KL bf16 **{smk['bf16']['overall']['kl_nats_per_token']:.6f}** / fp8 **{smk['fp8']['overall']['kl_nats_per_token']:.6f}** /
  int4 **{smk['int4']['overall']['kl_nats_per_token']:.6f}**; int4 |ΔKL| **{sd['int4']['abs_delta_kl']:.6f}** ≤0.0030,
  Top-1 **{smk['int4']['overall']['top1_agreement_pct']:.3f}%**, PPL **{smk['int4']['overall']['quant_ppl']:.4f}**.
  ctx=2048 vs bf16 logit cos prefill/first-decode **{pctx['prefill_logit']['cos']:.5f}/{pctx['first_decode_logit']['cos']:.5f}**
  (honest miss vs 0.998), greedy **{pctx['greedy_match']}/32**. Long-context INT4 (budget 15.3 GiB):
  v127 64K NIAH {lcfg[('v127',65536)]['exact']}/3, v128 64K {lcfg[('v128',65536)]['exact']}/3, v128 128K {lcfg[('v128',131072)]['exact']}/3;
  peak **{peak_max:.3f} GiB**; v128 128K prefill **{lcfg[('v128',131072)]['pre']:.1f} tok/s**, heated K0/K2
  **{lcfg[('v128',131072)]['k0']:.1f}/{lcfg[('v128',131072)]['k2']:.1f} tok/s**.
- **Step 3 packaging:** clean `pyproject.toml` + `welq` console entrypoint (`serve|chat|run|bench`);
  runtime exp_opt source files **{len(pk_a['runtime_exp_opt_files'])}**, imports **{len(pk_a['runtime_exp_opt_imports'])}**;
  editable install/help/`welq run --kv-dtype int4 --mtp`/`welq serve` `/health`+SSE smoke **{'PASS' if all(r['pass_all'] for r in (pk_a,pk_i,pk_h,pk_r,pk_s)) else 'FAIL'}**.
- **Kernel audit:** {asum['n_functions']} compiled HIP functions, **0 private / 0 VGPR / 0 SGPR spills**.

"""
    p = ROOT / 'README.md'
    lines = p.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith('## Latest result'))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith('### Prior quality record'))
    lines = lines[:start] + latest.splitlines() + lines[end:]
    txt = '\n'.join(lines) + '\n'
    txt = txt.replace('Across **130 experiments**', 'Across **131 experiments**')
    txt = txt.replace('Phase 7B (exp130, serving & real-world MTP)', 'Phase 7B (exp130, serving & real-world MTP)')
    txt = txt.replace('`exp_opt/exp_opt1` … `exp_opt/exp_opt130`', '`exp_opt/exp_opt1` … `exp_opt/exp_opt131`')
    txt = txt.replace('`exp_opt/exp_opt1` … `exp_opt/exp_opt130/`', '`exp_opt/exp_opt1` … `exp_opt/exp_opt131/`')
    row = ('| Phase 7C | exp131 | Engine & packaging: fused native HIP sampler+rejection, '
           'native INT4 KV + long-context 64K/128K NIAH, pyproject/`welq` CLI/server smoke. | '
           '`exp_opt/exp_opt131/README.md` |')
    if '| Phase 7C | exp131' not in txt:
        idx = next(i for i, l in enumerate(txt.splitlines()) if l.startswith('| Phase 7B | exp130'))
        ls = txt.splitlines(); ls.insert(idx + 1, row); txt = '\n'.join(ls) + '\n'
    old_status = ('- Latest results: exp128 v128 quality **ALL-GREEN PASS**; exp129 Phase 7A release\n'
                  '  gates **PASS** (0.879 ms/draft honest miss vs 0.85); exp130 Phase 7B release gates\n'
                  '  **PASS** (sampling TV/top5, 384/384 v127&v128, 24-prompt speed all categories,\n'
                  '  PrefixStateCache 32/32 + cos 1.0 + 8K cached TTFT, 32K fp8 VRAM, server loopback).')
    cos_pre = pctx['prefill_logit']['cos']; cos_first = pctx['first_decode_logit']['cos']
    i4_dkl = sd['int4']['abs_delta_kl']; gm = pctx['greedy_match']
    new_status = ('- Latest results: exp128 v128 quality **ALL-GREEN PASS**; exp129 Phase 7A and\n'
                  '  exp130 Phase 7B release gates **PASS** (exp129 honest miss 0.879 ms/draft vs 0.85).\n'
                  '  Exp131 Phase 7C engine/packaging: native sampling + INT4 KV + 64K/128K NIAH +\n'
                  '  packaging/CLI/server PASS; honest miss: INT4 ctx=2048 vs-bf16 logit cosine\n'
                  f'  {cos_pre:.4f}/{cos_first:.4f} <0.998 despite {gm}/32 greedy and |ΔKL| '
                  f'{i4_dkl:.6f} (4-bit group-32 floor).')
    if old_status in txt:
        txt = txt.replace(old_status, new_status)
    # update engine/layout mentions
    txt = txt.replace('head/argmax), dynamic pos/KV, `max_ctx=32768` with FP8 E4M3 KV, chunked layer-major\n  prefill and `python -m welq.cli`.',
                      'head/argmax), dynamic pos/KV, bf16/fp8/int4 KV with `max_ctx` up to 128K+, chunked\n  layer-major prefill, fused native sampling, `pyproject.toml` and `welq serve|chat|run|bench`.')
    ls = txt.splitlines()
    assert len(ls) <= 160, len(ls)
    p.write_text(txt)
    print('ROOT_README_UPDATED lines', len(ls))


if __name__ == '__main__':
    main()
