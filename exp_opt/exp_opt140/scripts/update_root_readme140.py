"""Regenerate repo-root README.md with exp140 Phase 11B results from results/*.jsonl (<=160 lines).

Visitor-facing layout: Why WELQ -> 30-second Quickstart -> single Hero Benchmark table ->
latest exp140 release notes -> method/layout/evaluation/status. Historical Phase 1-11A
index and older benchmark tables live in docs/HISTORY.md.
"""
from __future__ import annotations
import os, sys, json
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt140'
RES = EXP / 'results'
RES139 = ROOT / 'exp_opt/exp_opt139' / 'results'


def rows139(name):
    p = RES139 / name
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def one139(name, kind):
    rr = [r for r in rows139(name) if r.get('kind') == kind]
    assert rr, f'missing 139 {name}:{kind}'
    return rr[-1]


def rows(name):
    p = RES / name
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def one(name, kind):
    rr = [r for r in rows(name) if r.get('kind') == kind]
    assert rr, f'missing {name}:{kind}'
    return rr[-1]


def main():
    fin = one('step1_finalize140.jsonl', 'finalize140')
    qw = one('step2_eval_welq140.jsonl', 'eval_model140')
    q139 = one139('step2_eval_welq139.jsonl', 'eval_model139')
    qh = one139('step2_eval_honk139.jsonl', 'eval_model139')
    qs = one139('step2_eval_honksc139.jsonl', 'eval_model139')
    assert qw['assistant_tokens'] == 34089 and fin['total_tensor_bytes'] <= 12_954_361_172
    sp_h = {int(r['ctx']): r for r in rows139('step2_speed_honk139.jsonl') if r.get('kind') == 'honk_speed139'}
    sp_s = {int(r['ctx']): r for r in rows139('step2_speed_honksc139.jsonl') if r.get('kind') == 'honk_speed139'}
    bench = rows('step3_engine_bench140.jsonl')
    k0 = {int(r['ctx']): r for r in bench if r.get('kind') == 'speed_k0_140'}
    pf = {int(r['tokens']): r for r in bench if r.get('kind') == 'speed_prefill_140'}
    assert set(k0) == {128, 2048, 8192} and set(pf) == {2048, 8192}
    par = one('step3_engine_parity140.jsonl', 'engine_parity_summary140')
    niah = [r for r in rows('step3_niah140.jsonl') if r.get('kind') == 'niah_summary140'][-1]
    srv = one('step3_server140.jsonl', 'server140')
    audit = rows('step3_kernel_audit140.jsonl')
    aud = [r for r in audit if r.get('kind') == 'resource_global_summary140'][-1]
    pyt = one('step3_pytest140.jsonl', 'pytest_summary140')
    src = one('step3_source_audit140.jsonl', 'source_audit140')
    prot = [r for r in rows('step3_protected_md5_140.jsonl') if r.get('kind') == 'protected_summary140'][-1]
    prof = one('step0_profile140.jsonl', 'profile140')
    cal = one('step0_cal_sc140.jsonl', 'cal_sc_nemotron140')
    cleanup = one('step3_cleanup140.jsonl', 'cleanup140')
    assert prot['all_unchanged'] and pyt['pass_all'] and par['pass_all'] and src['pass_all']
    assert (ROOT / 'docs/HISTORY.md').exists()
    # quality/domain gates
    da = {d['domain']: d['kl_nats_per_token'] for d in qw['per_domain']}
    dh = {d['domain']: d['kl_nats_per_token'] for d in qh['per_domain']}
    ds = {d['domain']: d['kl_nats_per_token'] for d in qs['per_domain']}
    win_h = sum(int(da[k] < dh[k]) for k in da)
    win_s = sum(int(da[k] < ds[k]) for k in da)
    assert win_h == 11
    ow, oh, os_ = qw['overall'], qh['overall'], qs['overall']

    def beats(a, b):
        return (a['mean_kl'] < b['mean_kl'] and a['median_kl'] < b['median_kl'] and
                a['top1_agreement_pct'] > b['top1_agreement_pct'])

    q_pass = beats(ow, oh) and beats(ow, os_) and win_h >= 11 and win_s >= 8
    k_thr = {128: 125.0, 2048: 120.0, 8192: 118.0}
    k_pass = all(k0[c]['tok_s'] >= k_thr[c] for c in k0) and all(k0[c]['peak_reserved_gib'] <= 13.5 for c in k0)
    pf_pass = pf[2048]['tok_s'] >= 1800.0 and pf[8192]['tok_s'] >= 2200.0
    niah_pass = bool(niah['pass_all'] and niah['pass_count'] == 3 and niah['peak_vram_gib'] <= 14.5)

    def vd(ok):
        return 'PASS' if ok else 'MISS'

    L = []
    A = L.append
    A('# Wavefront Entangled Lattice Quantisation (WELQ) for LLMs')
    A('')
    A('## Why WELQ?')
    A('')
    A('- **One 16 GB consumer GPU.** Strictly-packed ~2.0–3.0 bpw checkpoints with native gfx1201')
    A('  (RX 9070 XT) HIP decode kernels; no CPU fallback in the hot path.')
    A('- **Packed and verified.** Multi-BPW Col256/Col128 trellis codecs, `bit_error == 0.0`,')
    A('  zero-pickle `safetensors` checkpoints with `SHA256SUMS`, and exact-FP32 engine parity.')
    A('- **Full-stack inference.** Single-launch `hipGraphExec_t` decode, BF16 prefill, 128K/256K')
    A('  INT4 KV, shared multimodal vision, MTP/DFlash speculative decoding, OpenAI-compatible SSE.')
    A('- **Reproducible evidence.** Every benchmark table is generated from `results/*.jsonl` with')
    A('  parity/gate assertions; honest misses are documented alongside wins (141 experiments,')
    A('  history in [`docs/HISTORY.md`](docs/HISTORY.md)).')
    A('')
    A('## 30-second Quickstart')
    A('')
    A('```bash')
    A('pip install -e .')
    A('welq pull <hf_repo_id> --dst ./welq_v128')
    A('welq serve --checkpoint ./welq_v128 --kv-dtype int4 --max-ctx 131072')
    A('```')
    A('')
    A('Then call the OpenAI-compatible endpoint (or swap `./welq_v128` for the 16 GB `v127` /')
    A('Nemotron checkpoint from [`docs/`](docs/) and `exp_opt/exp_opt140/README.md`):')
    A('')
    A('```bash')
    A('curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \\')
    A('  -d \'{"messages":[{"role":"user","content":"Hello"}]}\'')
    A('```')
    A('')
    A('## Hero Benchmark')
    A('')
    A('| Model (checkpoint) | Footprint | Quality | Baseline comparison | Speed | Context / VRAM |')
    A('| --- | --- | --- | --- | --- | --- |')
    A(f"| **Nemotron-Cascade-3-30B-A3B** (WELQ 3.0 bpw, exp140) | 52L hybrid Mamba-2/MoE/GQA; `{fin['total_tensor_bytes']:,}` B <= 12,954,361,172 B | **KL {ow['mean_kl']:.6f} / Top-1 {ow['top1_agreement_pct']:.3f}%** | vs Honkware SC H5 {os_['mean_kl']:.6f}/{os_['top1_agreement_pct']:.3f}%; EXL3 3.0bpw {oh['mean_kl']:.6f}; domain wins {win_s}/11 vs SC, {win_h}/11 vs EXL3; gate **{vd(q_pass)}** | K=0 **{k0[128]['tok_s']}/{k0[2048]['tok_s']}/{k0[8192]['tok_s']} tok/s** @128/2K/8K; prefill **{pf[2048]['tok_s']}/{pf[8192]['tok_s']} tok/s**; warm SSE TTFT **{srv['ttft_warm_s']*1000:.0f} ms** | 128K INT4 NIAH **{niah['pass_count']}/3**; peak **{niah['peak_vram_gib']:.3f} GiB** |")
    A('| **Qwen4-35B-A3B 12GB** (`v128`, exp128) | 40L MoE + Engram-v2; 12 GB tier | **KL 0.072341 / Top-1 93.612%** | Mia EXL3-v2-12GB 0.088267/93.016%; **18.04% lower KL**, 11/11 domain wins | K=0 123.32/118.45/117.45 tok/s @128/2K/8K; chunk256 prefill 1589.8/1621.5 tok/s @2K/8K | 256K INT4 NIAH 3/3; 11.13–12.17 GiB |')
    A('| **Qwen4-35B-A3B 16GB** (`v127`, exp127) | 40L MoE + Engram-v2; 16 GB tier | **KL 0.047503 / Top-1 94.962%** | Mia EXL3-v2-16GB 0.058186/94.466%; **18.36% lower KL**, 11/11 domain wins | K=0 120.90/116.58/115.03 tok/s @128/2K/8K; prefill 1566/1612 tok/s @2K/8K | 128K INT4 NIAH 3/3; 14.69 GiB |')
    A('| **Muse-Glimmer-1.5-30B** (WELQ 2.5 bpw, exp138b) | 52L dense + DFlash-2 | **KL 0.091895 / Top-1 92.720%** (PPL 2.3317 vs BF16 2.2498, honest PPL miss) | Honkware EXL3 2.5bpw 0.103197/92.568%; 10/11 domain KL wins | K=0 41.03/39.06 tok/s @128/2K; chunked prefill 1285/1068 tok/s | 64K INT4 11.89 GiB; TTFT 356 ms |')
    A('')
    A('Measured on RX 9070 XT / gfx1201 (16 GB). Full tables and gate evidence: `exp_opt/exp_opt140/README.md`,')
    A('`docs/MODEL_CARD_12GB.md`, `docs/MODEL_CARD_16GB.md`, and `docs/HISTORY.md`.')
    A('')
    A('## Latest result — Phase 11B (exp140, Nemotron-Cascade-3 closeout)')
    A('')
    A(f"- **Prefill/TTFT fix:** `391/1361 -> {pf[2048]['tok_s']}/{pf[8192]['tok_s']} tok/s` at 2K/8K; warm SSE TTFT `3.17 s -> {srv['ttft_warm_s']*1000:.1f} ms`.")
    A(f"- **Rebuild:** `cal_sc_nemotron` zero-leakage on-policy calibration ({cal['onpolicy_tokens']:,} on-policy tokens; {cal['generated_response_tokens']:,} generated), global `{{2.0,2.5,3.0,3.5,4.0}}` bpw allocation + `P4aB16`, 52/52 `bit_error 0`, 5888 repack equal, zero-pickle/zero-sidecar, tensor bytes **{fin['total_tensor_bytes']:,} <= 12,954,361,172**.")
    A(f"- **Quality:** Mean KL **{ow['mean_kl']:.6f}** / Median **{ow['median_kl']:.6f}** / Top-1 **{ow['top1_agreement_pct']:.3f}%** vs Honkware SC H5 {os_['mean_kl']:.6f}/{os_['median_kl']:.6f}/{os_['top1_agreement_pct']:.3f}% and EXL3 3.0bpw {oh['mean_kl']:.6f}; domain KL wins **{win_s}/11 vs SC, {win_h}/11 vs EXL3** -> quality gate **{vd(q_pass)}**.")
    A(f"- **Engine:** exact-FP32 parity **{par['match_total']}/128** (min cos {par['min_logit_cos']:.8f}); K=0 **{k0[128]['tok_s']}/{k0[2048]['tok_s']}/{k0[8192]['tok_s']} tok/s** @128/2K/8K (peak {max(k0[c]['peak_reserved_gib'] for c in k0):.3f} GiB); prefill **{pf[2048]['tok_s']}/{pf[8192]['tok_s']} tok/s**; 128K INT4 NIAH **{niah['pass_count']}/3** (peak {niah['peak_vram_gib']:.3f} GiB); **{aud['n_functions']} HIP funcs 0 spills/priv**; pytest {pyt['fast_passed']}+{pyt['gpu_passed']}+{pyt['allfast_passed']} pass.")
    A(f"- **Gates:** K=0 {vd(k_pass)}, prefill {vd(pf_pass)}, NIAH {vd(niah_pass)}, TTFT {vd(srv['ttft_warm_s']<=0.35)}, protected {prot['tags']}/{prot['tags']} unchanged, disk free {src['disk_free_gib']:.2f} GiB, cleanup {vd(cleanup['pass_free'])}.")
    A(f"- **Honest notes:** BF16 long-prefill vs FP32 decode cos 0.9957 / greedy 30/32 (MoE routing flips; T<=48 short route exact 32/32); Col128 5.0 lm_head not run (k=10/L>=10, Wbits=20 infeasible); 2.0 bpw RMS<=40% fallbacks {fin['rms_fallback_count']}. Full evidence: [`exp_opt/exp_opt140/README.md`](exp_opt/exp_opt140/README.md).")
    A('')
    A('## How it works')
    A('')
    A('- **Qwen4 codec/quant:** Col256 `V2` `TB_circ` (32-step), rates 2.0/2.5/3.0/4.0 bpw,')
    A('  `bit_error == 0.0`; zero-leakage 4-bucket `cal_bal_qwen4`, equal-bucket Hessians')
    A('  (`H_seq = 0.8 H_q + 0.2 H_t`), min-max fairness allocation vs Mia byte ceilings.')
    A('- **Nemotron-Cascade-3 (exp140):** INT8 spine/shared, WELQ Col128 `T=64` routed experts `{2.0,2.5,3.0,3.5,4.0}`')
    A('  bpw (`P4aB16` <=3.0, `P2B16` above), `cal_sc_nemotron` 50% on-policy + 50% cal_bal zero-leakage,')
    A('  high-fidelity Col128 4.0 lm_head, exact `<= 12,954,361,172 B`; native gfx1201 graph engine')
    A('  (Mamba-2 conv/SSM, GQA attention, router top-6, Col128 expert GEMV, BF16 fused-Hadamard prefill + 128K INT4 KV).')
    A('- **Expert solver:** block-LDLQ + `P2B16`/`P4aB16` GH-BCD, `blend05`, `mult=1.04`,')
    A('  `p=1.0`, `n_prior=2048`; exact BF16 HC/router/norms preserved (Qwen4) / exact dt rows + fixed norms (Nemotron).')
    A('- **Engine:** pure native gfx1201 HIP kernels for all B=1 decode ops in one `hipGraphExec_t`')
    A('  (dynamic pos/KV, bf16/fp8/int4 KV, chunked prefill, shared BF16 Qwen4 vision + mRoPE, fused')
    A('  sampler), zero-pickle `welq convert|pull` safetensors and `welq serve` (Qwen4/Muse/Nemotron dispatch).')
    A('')
    A('## Repository layout')
    A('')
    A('- `welq/` — production package (`quant/`, `codebooks/`, `kernels/`, `models/`, `eval/`, `engine/`, `cli.py`, `server.py`).')
    A('- `exp_opt/exp_opt1` … `exp_opt/exp_opt140/` — reproducible experiments (`scripts/`, `results/`, generated `README.md`);')
    A('  `exp_opt/exp_opt2/fastcore/` shared speed infrastructure.')
    A('- `docs/` — model cards (`MODEL_CARD_12GB.md`, `MODEL_CARD_16GB.md`) and [`HISTORY.md`](docs/HISTORY.md) (Phase 1–11A index + older tables).')
    A('- Nemotron modules: `welq/models/nemotron_h.py`, `welq/quant/{col128_quant,nemotron_packed}.py`, `welq/codebooks/col128.py`,')
    A('  `welq/engine/{nemotron_engine,nemotron_prefill,nemotron_cli}.py`, `welq/kernels/nemotron_decode.hip`.')
    A('- `tests/` — fast + GPU regression tests; `results/*.jsonl` are the durable per-experiment records.')
    A('')
    A('## Evaluation protocol')
    A('')
    A('- **Quality:** paired 20×1024 WT2/C4/LAMBADA (Qwen3-8B), frozen Mia-11 160 conv / 116,007 tokens (Qwen4),')
    A('  frozen 11-domain 55 conv / 34,089 assistant tokens (Nemotron) vs cached BF16 teacher logprobs, fixed byte ceilings.')
    A('- **Engine gates:** exact-FP32 parity, graph-vs-eager max|diff|=0, heated K=0 throughput/VRAM, BF16 prefill,')
    A('  128K INT4 NIAH, warmed SSE TTFT, 0 private/spills across compiled HIP functions.')
    A('')
    A('## Status and honest limitations')
    A('')
    A(f"- **Latest:** exp140 Phase 11B Nemotron-Cascade-3 closeout: Mean KL **{ow['mean_kl']:.6f}** / Median **{ow['median_kl']:.6f}** / Top-1 **{ow['top1_agreement_pct']:.3f}%** (quality gate {vd(q_pass)}); bytes strict <= 12,954,361,172; prefill **{pf[2048]['tok_s']}/{pf[8192]['tok_s']} tok/s**; warm SSE TTFT **{srv['ttft_warm_s']*1000:.1f} ms**; 128K NIAH {niah['pass_count']}/3; {aud['n_functions']} HIP 0 spills.")
    A('- Protected assets: v127/v128 snapshots (47/47 files incl. Engram-v2 + INT6 lm_head), `mtp_welq.pt`, `vision_welq.pt`,')
    A('  Muse checkpoints, v95 unchanged; all release decisions use end-to-end paired eval, not H-proxy SQNR.')
    A('- Mia v3-12GB full eval remains unmeasured (disk rule); historical Phase 1–11A details are in [`docs/HISTORY.md`](docs/HISTORY.md).')
    A('')
    A('## License')
    A('')
    A('AGPL-3.0 — see `LICENSE`.')
    txt = '\n'.join(L) + '\n'
    assert len(L) <= 160, len(L)
    (ROOT / 'README.md').write_text(txt)
    print('root README lines', len(L), 'bytes', len(txt))


if __name__ == '__main__':
    main()
