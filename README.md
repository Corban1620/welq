# Wavefront Entangled Lattice Quantisation (WELQ) for LLMs

## Why WELQ?

- **One 16 GB consumer GPU.** Strictly-packed ~2.0–3.0 bpw checkpoints with native gfx1201
  (RX 9070 XT) HIP decode kernels; no CPU fallback in the hot path.
- **Packed and verified.** Multi-BPW Col256/Col128 trellis codecs, `bit_error == 0.0`,
  zero-pickle `safetensors` checkpoints with `SHA256SUMS`, and exact-FP32 engine parity.
- **Full-stack inference.** Single-launch `hipGraphExec_t` decode, BF16 prefill, 128K/256K
  INT4 KV, shared multimodal vision, MTP/DFlash speculative decoding, OpenAI-compatible SSE.
- **Reproducible evidence.** Every benchmark table is generated from `results/*.jsonl` with
  parity/gate assertions; honest misses are documented alongside wins (141 experiments,
  history in [`docs/HISTORY.md`](docs/HISTORY.md)).

## 30-second Quickstart

```bash
pip install -e .
welq pull <hf_repo_id> --dst ./welq_v128
welq serve --checkpoint ./welq_v128 --kv-dtype int4 --max-ctx 131072
```

Then call the OpenAI-compatible endpoint (or swap `./welq_v128` for the 16 GB `v127` /
Nemotron checkpoint from [`docs/`](docs/) and `exp_opt/exp_opt139/README.md`):

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

## Hero Benchmark

| Model (checkpoint) | Footprint | Quality | Baseline comparison | Speed | Context / VRAM |
| --- | --- | --- | --- | --- | --- |
| **Nemotron-Cascade-3-30B-A3B** (WELQ 3.0 bpw, exp139) | 52L hybrid Mamba-2/MoE/GQA; `12,954,242,176` B <= 12,954,361,172 B | **KL 0.028691 / Top-1 94.497%** | vs Honkware SC H5 0.023591/95.556%; EXL3 3.0bpw 0.036521; domain wins 3/11 vs SC, 11/11 vs EXL3; quality gate **MISS** | K=0 **131.67/129.82/125.04 tok/s** @128/2K/8K; prefill **391.04/1360.89 tok/s**; warm SSE TTFT **3172 ms** | 128K INT4 NIAH **3/3**; peak **14.183 GiB** |
| **Qwen4-35B-A3B 12GB** (`v128`, exp128) | 40L MoE + Engram-v2; 12 GB tier | **KL 0.072341 / Top-1 93.612%** | Mia EXL3-v2-12GB 0.088267/93.016%; **18.04% lower KL**, 11/11 domain wins | K=0 123.32/118.45/117.45 tok/s @128/2K/8K; chunk256 prefill 1589.8/1621.5 tok/s @2K/8K | 256K INT4 NIAH 3/3; 11.13–12.17 GiB |
| **Qwen4-35B-A3B 16GB** (`v127`, exp127) | 40L MoE + Engram-v2; 16 GB tier | **KL 0.047503 / Top-1 94.962%** | Mia EXL3-v2-16GB 0.058186/94.466%; **18.36% lower KL**, 11/11 domain wins | K=0 120.90/116.58/115.03 tok/s @128/2K/8K; prefill 1566/1612 tok/s @2K/8K | 128K INT4 NIAH 3/3; 14.69 GiB |
| **Muse-Glimmer-1.5-30B** (WELQ 2.5 bpw, exp138b) | 52L dense + DFlash-2 | **KL 0.091895 / Top-1 92.720%** (PPL 2.3317 vs BF16 2.2498, honest PPL miss) | Honkware EXL3 2.5bpw 0.103197/92.568%; 10/11 domain KL wins | K=0 41.03/39.06 tok/s @128/2K; chunked prefill 1285/1068 tok/s | 64K INT4 11.89 GiB; TTFT 356 ms |

Measured on RX 9070 XT / gfx1201 (16 GB). Full tables and gate evidence: `exp_opt/exp_opt139/README.md`,
`docs/MODEL_CARD_12GB.md`, `docs/MODEL_CARD_16GB.md`, and `docs/HISTORY.md`.

## Latest result — Phase 11A (exp139, Nemotron-Cascade-3-30B-A3B hybrid WELQ 3.0bpw + native engine)

- **First hybrid Mamba-2 + top-6 MoE + GQA NoPE model:** 52 layers (23 Mamba-2 + 23 MoE + 6
  attention); INT8 spine/shared, WELQ Col128 `T=64` routed experts, INT5 head, strict `<= Honkware
  3.0bpw` bytes, frozen 11-domain head-to-head (55 convs / 34,089 assistant tokens).
- **PASS gates:** byte buckets, 52/52 `bit_error 0`, 5888 repack checks, zero-pickle/zero-sidecar,
  exact-FP32 parity 128/128 (min cos 0.99999923, graph-vs-eager 0.0, prefill-vs-decode 32/32),
  K=0 decode 131.67/129.82/125.04 tok/s, 128K INT4 NIAH 3/3, 89 HIP funcs 0 private/spills,
  pytest 5+1+49 pass, protected assets unchanged.
- **Honest misses:** quality gate misses SC H5 (Mean KL 0.028691 vs 0.023591, Median 0.003106 vs
  0.002082, Top-1 94.497% vs 95.556%) while beating Honkware EXL3 3.0bpw on all metrics and
  11/11 domains; BF16 prefill 391.04/1360.89 tok/s vs >=1800; warm SSE TTFT 3.172 s vs <=1.0 s.
- **Next:** Phase 11B (exp140) is rebuilding with fixed Mamba scan, on-policy `cal_sc_nemotron`,
  global `{2.0,2.5,3.0,3.5,4.0}` allocation + `P4aB16`, high-fidelity head, and the optimized
  prefill/TTFT path. Full exp139 evidence: [`exp_opt/exp_opt139/README.md`](exp_opt/exp_opt139/README.md).

## How it works

- **Qwen4 codec/quant:** Col256 `V2` `TB_circ` (32-step), rates 2.0/2.5/3.0/4.0 bpw,
  `bit_error == 0.0`; zero-leakage 4-bucket `cal_bal_qwen4`, equal-bucket Hessians
  (`H_seq = 0.8 H_q + 0.2 H_t`), min-max fairness allocation vs Mia byte ceilings.
- **Nemotron-Cascade-3 (exp139):** INT8 spine/shared, WELQ Col128 `T=64` (P2B16, blend05, mult 1.04)
  routed experts 2.5/3.0 bpw, INT5 row-symmetric head, `cal_bal_nemotron` 4×48×2048 zero-leakage,
  exact `<= Honkware 3.0bpw` buckets; native gfx1201 graph engine (Mamba-2 conv/SSM, GQA attention,
  router top-6, Col128 expert GEMV, INT5 head, BF16 prefill + 128K INT4 KV).
- **Expert solver:** block-LDLQ + `P2B16`/`P4aB16` GH-BCD, `blend05`, `mult=1.04`,
  `p=1.0`, `n_prior=2048`; exact BF16 HC/router/norms preserved (Qwen4) / exact dt rows + fixed norms (Nemotron).
- **Engine:** pure native gfx1201 HIP kernels for all B=1 decode ops in one `hipGraphExec_t`
  (dynamic pos/KV, bf16/fp8/int4 KV, chunked prefill, shared BF16 Qwen4 vision + mRoPE, fused
  sampler), zero-pickle `welq convert|pull` safetensors and `welq serve` (Qwen4/Muse/Nemotron dispatch).

## Repository layout

- `welq/` — production package (`quant/`, `codebooks/`, `kernels/`, `models/`, `eval/`, `engine/`, `cli.py`, `server.py`).
- `exp_opt/exp_opt1` … `exp_opt/exp_opt140/` — reproducible experiments (`scripts/`, `results/`, generated `README.md`);
  `exp_opt/exp_opt2/fastcore/` shared speed infrastructure.
- `docs/` — model cards (`MODEL_CARD_12GB.md`, `MODEL_CARD_16GB.md`) and [`HISTORY.md`](docs/HISTORY.md) (Phase 1–11A index + older tables).
- Nemotron modules: `welq/models/nemotron_h.py`, `welq/quant/{col128_quant,nemotron_packed}.py`, `welq/codebooks/col128.py`,
  `welq/engine/{nemotron_engine,nemotron_prefill,nemotron_cli}.py`, `welq/kernels/nemotron_decode.hip`.
- `tests/` — fast + GPU regression tests; `results/*.jsonl` are the durable per-experiment records.

## Evaluation protocol

- **Quality:** paired 20×1024 WT2/C4/LAMBADA (Qwen3-8B), frozen Mia-11 160 conv / 116,007 tokens (Qwen4),
  frozen 11-domain 55 conv / 34,089 assistant tokens (Nemotron) vs cached BF16 teacher logprobs, fixed byte ceilings.
- **Engine gates:** exact-FP32 parity, graph-vs-eager max|diff|=0, heated K=0 throughput/VRAM, BF16 prefill,
  128K INT4 NIAH, warmed SSE TTFT, 0 private/spills across compiled HIP functions.

## Status and honest limitations

- Latest: exp139 Phase 11A Nemotron-Cascade-3-30B-A3B WELQ 3.0bpw. Byte buckets strict <= Honkware 3.0bpw,
  52/52 bit_error 0, Mean KL 0.028691 / Median 0.003106 / Top-1 94.497% vs EXL3 3.0bpw 0.036521/0.003835/94.142%
  (11/11 domains) and SC H5 0.023591/0.002082/95.556% (3/11 domains) — honest quality miss vs SC H5.
- exp139 engine: exact-FP32 parity 128/128, 128K INT4 NIAH 3/3 peak 14.183 GiB, K=0 131.67/129.82/125.04 tok/s,
  BF16 prefill 391.04/1360.89 tok/s and warm SSE TTFT 3.172 s are honest misses; 89 HIP functions 0 private/spills.
- Protected assets: v127/v128 snapshots (47/47 files incl. Engram-v2 + INT6 lm_head), `mtp_welq.pt`, `vision_welq.pt`,
  Muse checkpoints, v95 unchanged; all release decisions use end-to-end paired eval, not H-proxy SQNR.
- Historical Phase 1–11A index and older Qwen3/Qwen4 benchmark tables: [`docs/HISTORY.md`](docs/HISTORY.md).

## License

AGPL-3.0 — see `LICENSE`.
