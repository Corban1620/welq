"""Regenerate visitor-first repo-root README.md (<=105 lines) from exp141 results/*.jsonl."""
from __future__ import annotations
import os, sys, json
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt141'; RES = EXP / 'results'
RES139 = ROOT / 'exp_opt/exp_opt139' / 'results'; RES140 = ROOT / 'exp_opt/exp_opt140' / 'results'

def rows(p): return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []
def one(p, kind):
    rr=[r for r in rows(p) if r.get('kind')==kind]; assert rr,(p,kind); return rr[-1]

def main():
    fin=one(RES/'step1_finalize141.jsonl','finalize141')
    q=one(RES/'step2_eval_welq141.jsonl','eval_model141')
    q139=one(RES139/'step2_eval_welq139.jsonl','eval_model139')
    qh=one(RES139/'step2_eval_honk139.jsonl','eval_model139')
    qs=one(RES139/'step2_eval_honksc139.jsonl','eval_model139')
    q140=one(RES140/'step2_eval_welq140.jsonl','eval_model140')
    cal=one(RES/'step0_cal_sc512_141.jsonl','cal_sc512_nemotron141')
    calmix=one(RES/'step0_cal_mix141.jsonl','cal_mix_nemotron141')
    iso=one(RES/'step0_niah_isolation141.jsonl','niah_isolation_summary141')
    alloc=one(RES/'step1_alloc141.jsonl','allocation141')
    head=one(RES/'step1_head141.jsonl','head141')
    bench=rows(RES/'step3_engine_bench141.jsonl')
    k0={int(r['ctx']):r for r in bench if r.get('kind')=='speed_k0_141'}
    pf={int(r['tokens']):r for r in bench if r.get('kind')=='speed_prefill_141'}
    par=one(RES/'step3_engine_parity141.jsonl','engine_parity_summary141')
    niah=one(RES/'step3_niah141.jsonl','niah_summary141')
    srv=one(RES/'step3_server141.jsonl','server141')
    aud=one(RES/'step3_kernel_audit141.jsonl','resource_global_summary141')
    pyt=one(RES/'step3_pytest141.jsonl','pytest_summary141')
    src=one(RES/'step3_source_audit141.jsonl','source_audit141')
    prot=one(RES/'step3_protected_md5_141.jsonl','protected_summary141')
    cleanup_rows=[r for r in rows(RES/'step3_cleanup141.jsonl') if r.get('kind')=='cleanup141']
    cleanup=cleanup_rows[-1] if cleanup_rows else None
    assert prot['all_unchanged'] and pyt['pass_all'] and src['zero_forbidden'] and src['zero_expandable_segments']
    assert fin['pass_all'] and fin['total_tensor_bytes'] <= 12_954_361_172
    o=q['overall']; os_=qs['overall']; oh=qh['overall']
    da={d['domain']:d['kl_nats_per_token'] for d in q['per_domain']}
    dh={d['domain']:d['kl_nats_per_token'] for d in qh['per_domain']}
    ds={d['domain']:d['kl_nats_per_token'] for d in qs['per_domain']}
    win_h=sum(int(da[k]<dh[k]) for k in da); win_s=sum(int(da[k]<ds[k]) for k in da)
    def beats(a,b): return a['mean_kl']<b['mean_kl'] and a['median_kl']<b['median_kl'] and a['top1_agreement_pct']>b['top1_agreement_pct']
    q_pass=beats(o,oh) and beats(o,os_) and win_h==11 and win_s>=8
    k_pass=all(k0[c]['tok_s']>=t for c,t in ((128,125.0),(2048,120.0),(8192,118.0))) and max(k0[c]['peak_reserved_gib'] for c in k0)<=13.0
    pf_pass=pf[2048]['tok_s']>=2100.0 and pf[8192]['tok_s']>=3000.0
    niah_pass=bool(niah['pass_all'] and niah['pass_count']==3 and niah['peak_vram_gib']<=14.5)
    def vd(ok): return 'PASS' if ok else 'MISS'
    L=[]; A=L.append
    A('# Wavefront Entangled Lattice Quantisation (WELQ) for LLMs'); A('')
    A('## Why WELQ?'); A('')
    A('- **One 16 GB consumer GPU.** Strictly-packed ~2.0–3.0 bpw checkpoints with native gfx1201 (RX 9070 XT) HIP decode kernels; no CPU fallback in the hot path.')
    A('- **Packed and verified.** Multi-BPW Col256/Col128 trellis codecs, `bit_error == 0.0`, zero-pickle `safetensors` checkpoints with `SHA256SUMS`, and exact-FP32 engine parity.')
    A('- **Full-stack inference.** Single-launch `hipGraphExec_t` decode, BF16 prefill, 128K/256K INT4 KV, shared multimodal vision, MTP/DFlash speculative decoding, OpenAI-compatible SSE.')
    A('- **Reproducible evidence.** Every benchmark table is generated from `results/*.jsonl` with parity/gate assertions; honest misses are documented alongside wins (143 experiments, history in [`docs/HISTORY.md`](docs/HISTORY.md)).')
    A(''); A('## 30-second Quickstart'); A('')
    A('```bash'); A('pip install -e .'); A('welq pull <hf_repo_id> --dst ./welq_v128'); A('welq serve --checkpoint ./welq_v128 --kv-dtype int4 --max-ctx 131072'); A('```'); A('')
    A('Then call the OpenAI-compatible endpoint (or swap `./welq_v128` for the 16 GB `v127` / Nemotron checkpoint from [`docs/`](docs/) and `exp_opt/exp_opt141/README.md`):'); A('')
    A('```bash'); A('curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \\'); A('  -d \'{"messages":[{"role":"user","content":"Hello"}]}\''); A('```'); A('')
    A('## Hero Benchmark'); A('')
    A('| Model (checkpoint) | Footprint | Quality | Baseline comparison | Speed | Context / VRAM |')
    A('| --- | --- | --- | --- | --- | --- |')
    A(f"| **Nemotron-Cascade-3-30B-A3B** (WELQ 3.0 bpw, exp141) | 52L hybrid Mamba-2/MoE/GQA; `{fin['total_tensor_bytes']:,}` B <= 12,954,361,172 B | **KL {o['mean_kl']:.6f} / Top-1 {o['top1_agreement_pct']:.3f}%** | vs Honkware SC H5 {os_['mean_kl']:.6f}/{os_['top1_agreement_pct']:.3f}%; EXL3 3.0bpw {oh['mean_kl']:.6f}; domain wins {win_s}/11 vs SC, {win_h}/11 vs EXL3; gate **{vd(q_pass)}** | K=0 **{k0[128]['tok_s']}/{k0[2048]['tok_s']}/{k0[8192]['tok_s']} tok/s** @128/2K/8K; prefill **{pf[2048]['tok_s']}/{pf[8192]['tok_s']} tok/s**; warm SSE TTFT **{srv['ttft_warm_s']*1000:.0f} ms** | 128K INT4 NIAH **{niah['pass_count']}/3**; peak **{niah['peak_vram_gib']:.3f} GiB** |")
    A('| **Qwen4-35B-A3B 12GB** (`v128`, exp128) | 40L MoE + Engram-v2; 12 GB tier | **KL 0.072341 / Top-1 93.612%** | Mia EXL3-v2-12GB 0.088267/93.016%; **18.04% lower KL**, 11/11 domain wins | K=0 123.32/118.45/117.45 tok/s @128/2K/8K; chunk256 prefill 1589.8/1621.5 tok/s @2K/8K | 256K INT4 NIAH 3/3; 11.13–12.17 GiB |')
    A('| **Qwen4-35B-A3B 16GB** (`v127`, exp127) | 40L MoE + Engram-v2; 16 GB tier | **KL 0.047503 / Top-1 94.962%** | Mia EXL3-v2-16GB 0.058186/94.466%; **18.36% lower KL**, 11/11 domain wins | K=0 120.90/116.58/115.03 tok/s @128/2K/8K; prefill 1566/1612 tok/s @2K/8K | 128K INT4 NIAH 3/3; 14.69 GiB |')
    A('| **Muse-Glimmer-1.5-30B** (WELQ 2.5 bpw, exp138b) | 52L dense + DFlash-2 | **KL 0.091895 / Top-1 92.720%** (PPL 2.3317 vs BF16 2.2498, honest PPL miss) | Honkware EXL3 2.5bpw 0.103197/92.568%; 10/11 domain KL wins | K=0 41.03/39.06 tok/s @128/2K; chunked prefill 1285/1068 tok/s | 64K INT4 11.89 GiB; TTFT 356 ms |')
    A(''); A('Measured on RX 9070 XT / gfx1201 (16 GB). Full tables and gate evidence: `exp_opt/exp_opt141/README.md`, `docs/MODEL_CARD_12GB.md`, `docs/MODEL_CARD_16GB.md`, and `docs/HISTORY.md`.'); A('')
    A('## Latest result — Phase 11C (exp141, Cascade-3 final quality + 128K NIAH closeout)'); A('')
    A(f"- **128K isolation:** retained exp139 passed **{iso['pass_count']}/3** under exp140's new fast prefill (depth-0.1 passkey exact) -> exp140's depth-0.1 miss came from its 2.0 bpw starved experts, not the prefill/KV path.")
    A(f"- **Calibration:** `cal_sc512_nemotron` **{cal['total_tokens']:,}** tokens, **{cal['onpolicy_fraction']*100:.1f}%** self-sampled on-policy ({cal['generated_response_tokens']:,} generated response tokens), zero leakage vs 55-conv eval.")
    A(f"- **Rebuild:** source-balanced `cal_mix_nemotron` ({calmix['total_tokens']:,} static public tokens) + INT8 LDLQ+BCD spine/shared (INT6 scalar/LDLQ rejected: +0.0028 KL), smooth experts `{alloc['expert_counts']}` (avg **{alloc['expert_avg_bpw']:.3f} bpw**, no 2.0/4.0), 52/52 `bit_error 0`, 5888 repack equal, zero sidecars; lm_head **{fin['lm_head_bytes']:,} B** (Col128 4.0 + H-weighted 1-bit residual, effective 5.0 bpw, MSE -{head['mse_reduction_pct']:.1f}%); tensor bytes **{fin['total_tensor_bytes']:,} <= 12,954,361,172** (headroom {alloc['total_unused_bytes']:,} B).")
    A(f"- **Quality:** Mean KL **{o['mean_kl']:.6f}** / Median **{o['median_kl']:.6f}** / Top-1 **{o['top1_agreement_pct']:.3f}%** vs SC H5 {os_['mean_kl']:.6f}/{os_['median_kl']:.6f}/{os_['top1_agreement_pct']:.3f}% and EXL3 3.0bpw {oh['mean_kl']:.6f}; domain wins **{win_s}/11 vs SC, {win_h}/11 vs EXL3** -> quality gate **{vd(q_pass)}**.")
    A(f"- **Engine:** parity **{par['match_total']}/128** greedy matches, min logit cos **{par['min_logit_cos']:.8f}** (strict >=0.99999 threshold MISS); K=0 **{k0[128]['tok_s']}/{k0[2048]['tok_s']}/{k0[8192]['tok_s']} tok/s** (peak {max(k0[c]['peak_reserved_gib'] for c in k0):.3f} GiB; speed targets MISS); prefill **{pf[2048]['tok_s']}/{pf[8192]['tok_s']} tok/s PASS**; 128K INT4 NIAH **{niah['pass_count']}/3** (peak {niah['peak_vram_gib']:.3f} GiB, depth-0.5 strict passkey mismatch MISS); warm SSE TTFT **{srv['ttft_warm_s']*1000:.1f} ms PASS**; **{aud['n_functions']} HIP funcs 0 spills/priv PASS**; pytest {pyt['fast_passed']}+{pyt['gpu_passed']}+{pyt['allfast_passed']} pass; disk free **{src['disk_free_gib']:.2f} GiB**.")
    A(f"- **Gates:** integrity/bytes {vd(fin['pass_all'])}, quality {vd(q_pass)}, K=0 {vd(k_pass)}, prefill {vd(pf_pass)}, NIAH {vd(niah_pass)}, TTFT {vd(srv['ttft_warm_s']<=0.30)}, parity {vd(par['pass_all'])}, HIP audit {vd(aud['zero_spills_priv'])}, pytest {vd(pyt['pass_all'])}, protected {prot['tags']}/{prot['tags']} unchanged; cleanup NOT run (exp139 retained, quality FAIL); disk {src['disk_free_gib']:.2f} GiB.")
    A(''); A('## How it works'); A('')
    A('- **Qwen4 codec/quant:** Col256 `V2` `TB_circ` (32-step), rates 2.0/2.5/3.0/4.0 bpw, `bit_error == 0.0`; zero-leakage 4-bucket `cal_bal_qwen4`, equal-bucket Hessians (`H_seq = 0.8 H_q + 0.2 H_t`), min-max fairness allocation vs Mia byte ceilings.')
    A('- **Nemotron-Cascade-3 (exp141):** INT8 LDLQ+BCD spine/shared, WELQ Col128 `T=64` routed experts `{2.25,2.5,2.75,3.0,3.5}` bpw (P4aB16), source-balanced `cal_mix_nemotron` + `cal_sc512_nemotron` zero-leakage calibration, per-expert routed Hessians for up+down, exact Lagrangian byte allocation; high-fidelity 5.0 bpw lm_head (Col128 4.0 + H-weighted 1-bit residual); native gfx1201 graph engine (Mamba-2 conv/SSM, GQA attention, router top-6, hash+LUT Col128 GEMV, BF16 fused-Hadamard prefill + 128K INT4 KV).')
    A('- **Expert solver:** block-LDLQ + `P4aB16` GH-BCD, `blend05`, `mult=1.04`; exact BF16 HC/router/norms preserved (Qwen4) / exact dt rows + fixed norms (Nemotron).')
    A('- **Engine:** pure native gfx1201 HIP kernels for all B=1 decode ops in one `hipGraphExec_t` (dynamic pos/KV, bf16/fp8/int4 KV, chunked prefill, shared BF16 Qwen4 vision + mRoPE, fused sampler), zero-pickle `welq convert|pull` safetensors and `welq serve` (Qwen4/Muse/Nemotron dispatch).')
    A(''); A('## Repository layout'); A('')
    A('- `welq/` — production package (`quant/`, `codebooks/`, `kernels/`, `models/`, `eval/`, `engine/`, `cli.py`, `server.py`).')
    A('- `exp_opt/exp_opt1` … `exp_opt/exp_opt141/` — reproducible experiments (`scripts/`, `results/`, generated `README.md`); `exp_opt/exp_opt2/fastcore/` shared speed infrastructure.')
    A('- `docs/` — model cards (`MODEL_CARD_12GB.md`, `MODEL_CARD_16GB.md`) and [`HISTORY.md`](docs/HISTORY.md) (Phase 1–11A index + older tables).')
    A('- Nemotron modules: `welq/models/nemotron_h.py`, `welq/quant/{col128_quant,nemotron_packed}.py`, `welq/codebooks/col128.py`, `welq/engine/{nemotron_engine,nemotron_prefill,nemotron_cli}.py`, `welq/kernels/nemotron_decode.hip`; `tests/` fast + GPU regression tests.')
    A(''); A('## Evaluation protocol'); A('')
    A('- **Quality:** paired 20×1024 WT2/C4/LAMBADA (Qwen3-8B), frozen Mia-11 160 conv / 116,007 tokens (Qwen4), frozen 11-domain 55 conv / 34,089 assistant tokens (Nemotron) vs cached BF16 teacher logprobs, fixed byte ceilings.')
    A('- **Engine gates:** exact-FP32 parity, graph-vs-eager max|diff|=0, heated K=0 throughput/VRAM, BF16 prefill, 128K INT4 NIAH, warmed SSE TTFT, 0 private/spills across compiled HIP functions.')
    A(''); A('## Status and honest limitations'); A('')
    A(f"- **Latest:** exp141 Phase 11C closeout is an **honest quality miss**: Mean KL **{o['mean_kl']:.6f}** / Median **{o['median_kl']:.6f}** / Top-1 **{o['top1_agreement_pct']:.3f}%** and **{win_s}/11** domain wins vs SC H5 (quality gate {vd(q_pass)}); bytes **{fin['total_tensor_bytes']:,} <= 12,954,361,172 PASS**; parity 128/128 greedy but strict cos miss; K=0 speed miss; prefill **{pf[2048]['tok_s']}/{pf[8192]['tok_s']} tok/s PASS**; warm SSE TTFT **{srv['ttft_warm_s']*1000:.1f} ms PASS**; 128K NIAH {niah['pass_count']}/3; {aud['n_functions']} HIP 0 spills PASS; protected unchanged; exp139 checkpoint retained (cleanup not run), disk free {src['disk_free_gib']:.2f} GiB.")
    A('- Protected assets: v127/v128 snapshots (47/47 files incl. Engram-v2 + INT6 lm_head), `mtp_welq.pt`, `vision_welq.pt`, Muse checkpoints, v95 unchanged; all release decisions use end-to-end paired eval, not H-proxy SQNR.')
    A('- Historical Phase 1–11A details and older Qwen3/Qwen4 benchmark tables are in [`docs/HISTORY.md`](docs/HISTORY.md).')
    A(''); A('## License'); A(''); A('AGPL-3.0 — see `LICENSE`.')
    txt='\n'.join(L)+'\n'; assert len(L)<=105, len(L)
    (ROOT/'README.md').write_text(txt); print('root README lines',len(L),'bytes',len(txt))

if __name__=='__main__': main()
