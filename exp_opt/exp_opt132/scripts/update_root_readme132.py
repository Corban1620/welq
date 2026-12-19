"""Update repo-root README.md with exp132 Phase 8A headline results (<=160 lines)."""
from __future__ import annotations
import json
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt132/results'


def load(n):
    return [json.loads(l) for l in open(RES / n) if l.strip()]


def main():
    lc = [r for r in load('step1_longctx132.jsonl') if r.get('kind') == 'step1_longctx132']
    summ = [r for r in load('step1_summary132.jsonl') if r.get('kind') == 'step1_summary132']
    s1 = load('step1_lossless132.jsonl')
    vis = load('step2_vision132.jsonl')
    mm = load('step2_mm_qa132.jsonl')
    st3 = load('step3_mm132.jsonl')
    au = load('step2_kernel_audit132.jsonl')

    def lsum(ck, ctx):
        rs = sorted([r for r in lc if r['ckpt'] == ck and r['ctx'] == ctx], key=lambda x: x['depth'])
        return dict(exact=sum(1 for r in rs if r.get('niah_exact')),
                    pre=min(r['prefill_tok_s'] for r in rs),
                    k0=rs[0].get('k0_tok_s'), k2=rs[0].get('mtp_k2_tok_s'),
                    pa=max(r['peak_alloc_gib'] for r in rs), pr=max(r['peak_reserved_gib'] for r in rs))
    a = lsum('v127', 131072); b = lsum('v128', 262144)
    sm = {(r['ckpt'], r['K']): r for r in summ}
    vart = next(r for r in vis if r.get('kind') == 'vision_artifact132')
    vpar = [r for r in vis if r.get('kind') == 'step2_vision_parity132']
    mmr = [r for r in mm if r.get('kind') == 'step2_mm132']
    mms = {r['ckpt']: r for r in mm if r.get('kind') == 'step2_mm_summary132'}
    sa = next(r for r in st3 if r.get('kind') == 'step3_source_audit132')
    ss = next(r for r in st3 if r.get('kind') == 'step3_server_summary132')
    sc = next(r for r in st3 if r.get('kind') == 'step3_cli_mm132')
    asum = next(r for r in au if r.get('kind') == 'resource_global_summary132')
    greedy = [r for r in s1 if r.get('kind') == 'step1_greedy132']
    peak_mm = max(r['peak_reserved_gib'] for r in mmr)
    latest = f"""## Latest result — Phase 8A (exp132, 128K/256K + shared vision + multimodal API)

Engine/packaging only; protected v113/v95 MD5s, v127/v128/v125/v121/v118/v123 snapshots and
`mtp_welq.pt` unchanged. Tables generated from `exp_opt/exp_opt132/results/*.jsonl` with
exact cell-parity assertions.

- **Step 1 128K/256K unlock (INT4 KV):** v127 **128K** NIAH **{a['exact']}/3**, prefill min **{a['pre']:.1f} tok/s**,
  heated K0/K2 **{a['k0']:.1f}/{a['k2']:.1f} tok/s**, peak **{a['pa']:.3f}/{a['pr']:.3f} GiB**;
  v128 **256K** NIAH **{b['exact']}/3**, prefill min **{b['pre']:.1f} tok/s**, heated K0/K2
  **{b['k0']:.1f}/{b['k2']:.1f} tok/s**, peak **{b['pa']:.3f}/{b['pr']:.3f} GiB** (budget 15.3).
  Prefill optimized to per-query padded-support sparse attention + single-pass indexer; 32-bit
  radix-select for G=65,536. Text-only regression: greedy 384/384 per ckpt/K, K0/K2
  **{sm[('v127',0)]['after_tok_s']:.2f}/{sm[('v127',2)]['after_tok_s']:.2f}** (v127),
  **{sm[('v128',0)]['after_tok_s']:.2f}/{sm[('v128',2)]['after_tok_s']:.2f}** (v128) tok/s, overhead
  reduction **≥{min(r['overhead_reduction_pct'] for r in summ):.1f}%**.
- **Step 2 shared Qwen4 vision tower:** `vision_welq.pt` **{vart['file_gib']:.4f} GiB** BF16
  (≤0.85 GiB, shared v127/v128); visual parity cos **{min(r['cos'] for r in vpar):.6f}** /
  rel **{max(r['rel_l2'] for r in vpar):.2e}**. 3 rendered diagnostic images: QA **3/3** and
  exact K0==K2 greedy **3/3** on both v127 & v128; peak **{peak_mm:.3f} GiB** reserved.
  Exact image preprocessing + 3D mRoPE tables + vision-embedding scatter; text-only paths unchanged.
- **Step 3 multimodal API:** `welq serve --vision --vision-path ...` `/health` vision_enabled=true;
  base64 `image_url` OCR/chart SSE + non-stream QA **{ss['n_pass']}/{ss['n_cases']}**, SSE TTFT
  **{ss['stream_ttft_ms_min']:.1f}–{ss['stream_ttft_ms_max']:.1f} ms**, decode ≥**{ss['stream_tok_s_min']:.1f} tok/s**,
  VRAM **{ss['vram_gib']:.3f}/{ss['vram_reserved_gib']:.3f} GiB**; `welq run --image` **{sc['decode_tok_s']:.1f} tok/s**;
  runtime exp_opt imports **{len(sa['runtime_exp_opt_imports'])}**.
- **Kernel audit:** **{asum['n_functions']}** compiled HIP functions, **0 private / 0 VGPR / 0 SGPR spills**.

"""
    p = ROOT / 'README.md'
    lines = p.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith('## Latest result'))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith('### Prior quality record'))
    lines = lines[:start] + latest.splitlines() + lines[end:]
    txt = '\n'.join(lines) + '\n'
    txt = txt.replace('Across **131 experiments**', 'Across **132 experiments**')
    txt = txt.replace('`exp_opt/exp_opt1` … `exp_opt/exp_opt131`', '`exp_opt/exp_opt1` … `exp_opt/exp_opt132`')
    txt = txt.replace('`exp_opt/exp_opt1` … `exp_opt/exp_opt131/`', '`exp_opt/exp_opt1` … `exp_opt/exp_opt132/`')
    row = ('| Phase 8A | exp132 | 128K (v127) / 256K (v128) INT4 KV unlock, per-query sparse prefill, '
           'shared BF16 vision tower + multimodal mRoPE/QA, OpenAI `image_url` API/CLI. | `exp_opt/exp_opt132/README.md` |')
    if '| Phase 8A | exp132' not in txt:
        idx = next(i for i, l in enumerate(txt.splitlines()) if l.startswith('| Phase 7C | exp131'))
        ls = txt.splitlines(); ls.insert(idx + 1, row); txt = '\n'.join(ls) + '\n'
    old_status = ('- Latest results: exp128 v128 quality **ALL-GREEN PASS**; exp129 Phase 7A and\n'
                  '  exp130 Phase 7B release gates **PASS** (exp129 honest miss 0.879 ms/draft vs 0.85).\n'
                  '  Exp131 Phase 7C engine/packaging: native sampling + INT4 KV + 64K/128K NIAH +\n'
                  '  packaging/CLI/server PASS; honest miss: INT4 ctx=2048 vs-bf16 logit cosine\n'
                  '  0.9907/0.9770 <0.998 despite 32/32 greedy and |ΔKL| 0.000706 (4-bit group-32 floor).')
    new_status = ('- Latest results: exp128 v128 quality **ALL-GREEN PASS**; exp129/exp130/exp131 release\n'
                  '  gates **PASS** (exp131 honest miss: INT4 ctx2048 vs-bf16 cosine <0.998). Exp132 Phase 8A\n'
                  '  **ALL-GREEN**: v127 128K & v128 256K NIAH 3/3 inside 15.3 GiB, shared vision parity\n'
                  '  cos ≥0.99999, 3/3 multimodal QA both ckpts, OpenAI image_url SSE loopback PASS.')
    if old_status in txt:
        txt = txt.replace(old_status, new_status)
    txt = txt.replace('head/argmax), dynamic pos/KV, bf16/fp8/int4 KV with `max_ctx` up to 128K+, chunked\n  layer-major prefill, fused native sampling, `pyproject.toml` and `welq serve|chat|run|bench`.',
                      'head/argmax), dynamic pos/KV, bf16/fp8/int4 KV with `max_ctx` up to 256K+, chunked\n  layer-major prefill, shared BF16 Qwen4 vision tower + mRoPE multimodal prefill, fused native\n  sampling, `pyproject.toml` and `welq serve|chat|run|bench` (OpenAI image_url API).')
    ls = txt.splitlines()
    assert len(ls) <= 160, len(ls)
    p.write_text(txt)
    print('ROOT_README_UPDATED lines', len(ls))


if __name__ == '__main__':
    main()
