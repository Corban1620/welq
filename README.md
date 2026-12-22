# Wavefront Entangled Lattice Quantisation (WELQ) for LLMs

## Why WELQ?

- **One 16 GB consumer GPU.** Strictly-packed ~2.0–3.0 bpw checkpoints with native gfx1201 (RX 9070 XT) HIP decode kernels; no CPU fallback in the hot path.
- **Packed and verified.** Multi-BPW Col256/Col128 trellis codecs, `bit_error == 0.0`, zero-pickle `safetensors` checkpoints with `SHA256SUMS`, and exact-FP32 engine parity.
- **Full-stack inference.** Single-launch `hipGraphExec_t` decode, BF16 prefill, 128K/256K INT4 KV, shared multimodal vision, MTP/DFlash speculative decoding, OpenAI-compatible SSE.
- **Reproducible evidence.** Every benchmark table is generated from `results/*.jsonl` with parity/gate assertions; honest misses are documented alongside wins (143 experiments, history in [`docs/HISTORY.md`](docs/HISTORY.md)).

## 30-second Quickstart

```bash
pip install -e .
welq pull <hf_repo_id> --dst ./welq_v128
welq serve --checkpoint ./welq_v128 --kv-dtype int4 --max-ctx 131072
```

Then call the OpenAI-compatible endpoint (or swap `./welq_v128` for the 16 GB `v127` / Nemotron checkpoint from [`docs/`](docs/) and `exp_opt/exp_opt141/README.md`):

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

## Hero Benchmark

| Model (checkpoint) | Footprint | Quality | Baseline comparison | Speed | Context / VRAM |
| --- | --- | --- | --- | --- | --- |
| **Nemotron-Cascade-3-30B-A3B** (WELQ 3.0 bpw, exp141) | 52L hybrid Mamba-2/MoE/GQA; `12,953,279,876` B <= 12,954,361,172 B | **KL 0.022452 / Top-1 95.421%** | vs Honkware SC H5 0.023591/95.556%; EXL3 3.0bpw 0.036521; domain wins 5/11 vs SC, 11/11 vs EXL3; gate **MISS** | K=0 **120.65/118.89/114.75 tok/s** @128/2K/8K; prefill **2173.42/3187.51 tok/s**; warm SSE TTFT **246 ms** | 128K INT4 NIAH **2/3**; peak **14.419 GiB** |
| **Qwen4-35B-A3B 12GB** (`v128`, exp128) | 40L MoE + Engram-v2; 12 GB tier | **KL 0.072341 / Top-1 93.612%** | Mia EXL3-v2-12GB 0.088267/93.016%; **18.04% lower KL**, 11/11 domain wins | K=0 123.32/118.45/117.45 tok/s @128/2K/8K; chunk256 prefill 1589.8/1621.5 tok/s @2K/8K | 256K INT4 NIAH 3/3; 11.13–12.17 GiB |
| **Qwen4-35B-A3B 16GB** (`v127`, exp127) | 40L MoE + Engram-v2; 16 GB tier | **KL 0.047503 / Top-1 94.962%** | Mia EXL3-v2-16GB 0.058186/94.466%; **18.36% lower KL**, 11/11 domain wins | K=0 120.90/116.58/115.03 tok/s @128/2K/8K; prefill 1566/1612 tok/s @2K/8K | 128K INT4 NIAH 3/3; 14.69 GiB |
| **Muse-Glimmer-1.5-30B** (WELQ 2.5 bpw, exp138b) | 52L dense + DFlash-2 | **KL 0.091895 / Top-1 92.720%** (PPL 2.3317 vs BF16 2.2498, honest PPL miss) | Honkware EXL3 2.5bpw 0.103197/92.568%; 10/11 domain KL wins | K=0 41.03/39.06 tok/s @128/2K; chunked prefill 1285/1068 tok/s | 64K INT4 11.89 GiB; TTFT 356 ms |

Measured on RX 9070 XT / gfx1201 (16 GB). Full tables and gate evidence: `exp_opt/exp_opt141/README.md`, `docs/MODEL_CARD_12GB.md`, `docs/MODEL_CARD_16GB.md`, and `docs/HISTORY.md`.

## Latest result — Phase 11C (exp141, Cascade-3 final quality + 128K NIAH closeout)

- **128K isolation:** retained exp139 passed **3/3** under exp140's new fast prefill (depth-0.1 passkey exact) -> exp140's depth-0.1 miss came from its 2.0 bpw starved experts, not the prefill/KV path.
- **Calibration:** `cal_sc512_nemotron` **516,096** tokens, **87.3%** self-sampled on-policy (366,790 generated response tokens), zero leakage vs 55-conv eval.
- **Rebuild:** source-balanced `cal_mix_nemotron` (65,536 static public tokens) + INT8 LDLQ+BCD spine/shared (INT6 scalar/LDLQ rejected: +0.0028 KL), smooth experts `{'2.25': 295, '2.5': 3595, '2.75': 415, '3.0': 233, '3.5': 1350}` (avg **2.754 bpw**, no 2.0/4.0), 52/52 `bit_error 0`, 5888 repack equal, zero sidecars; lm_head **220,468,484 B** (Col128 4.0 + H-weighted 1-bit residual, effective 5.0 bpw, MSE -41.6%); tensor bytes **12,953,279,876 <= 12,954,361,172** (headroom 1,081,296 B).
- **Quality:** Mean KL **0.022452** / Median **0.002026** / Top-1 **95.421%** vs SC H5 0.023591/0.002082/95.556% and EXL3 3.0bpw 0.036521; domain wins **5/11 vs SC, 11/11 vs EXL3** -> quality gate **MISS**.
- **Engine:** parity **128/128** greedy matches, min logit cos **0.99987000** (strict >=0.99999 threshold MISS); K=0 **120.65/118.89/114.75 tok/s** (peak 12.359 GiB; speed targets MISS); prefill **2173.42/3187.51 tok/s PASS**; 128K INT4 NIAH **2/3** (peak 14.419 GiB, depth-0.5 strict passkey mismatch MISS); warm SSE TTFT **245.9 ms PASS**; **107 HIP funcs 0 spills/priv PASS**; pytest 4+1+60 pass; disk free **55.21 GiB**.
- **Gates:** integrity/bytes PASS, quality MISS, K=0 MISS, prefill PASS, NIAH MISS, TTFT PASS, parity MISS, HIP audit PASS, pytest PASS, protected 10/10 unchanged; cleanup NOT run (exp139 retained, quality FAIL); disk 55.21 GiB.

## How it works

- **Qwen4 codec/quant:** Col256 `V2` `TB_circ` (32-step), rates 2.0/2.5/3.0/4.0 bpw, `bit_error == 0.0`; zero-leakage 4-bucket `cal_bal_qwen4`, equal-bucket Hessians (`H_seq = 0.8 H_q + 0.2 H_t`), min-max fairness allocation vs Mia byte ceilings.
- **Nemotron-Cascade-3 (exp141):** INT8 LDLQ+BCD spine/shared, WELQ Col128 `T=64` routed experts `{2.25,2.5,2.75,3.0,3.5}` bpw (P4aB16), source-balanced `cal_mix_nemotron` + `cal_sc512_nemotron` zero-leakage calibration, per-expert routed Hessians for up+down, exact Lagrangian byte allocation; high-fidelity 5.0 bpw lm_head (Col128 4.0 + H-weighted 1-bit residual); native gfx1201 graph engine (Mamba-2 conv/SSM, GQA attention, router top-6, hash+LUT Col128 GEMV, BF16 fused-Hadamard prefill + 128K INT4 KV).
- **Expert solver:** block-LDLQ + `P4aB16` GH-BCD, `blend05`, `mult=1.04`; exact BF16 HC/router/norms preserved (Qwen4) / exact dt rows + fixed norms (Nemotron).
- **Engine:** pure native gfx1201 HIP kernels for all B=1 decode ops in one `hipGraphExec_t` (dynamic pos/KV, bf16/fp8/int4 KV, chunked prefill, shared BF16 Qwen4 vision + mRoPE, fused sampler), zero-pickle `welq convert|pull` safetensors and `welq serve` (Qwen4/Muse/Nemotron dispatch).

## Repository layout

- `welq/` — production package (`quant/`, `codebooks/`, `kernels/`, `models/`, `eval/`, `engine/`, `cli.py`, `server.py`).
- `exp_opt/exp_opt1` … `exp_opt/exp_opt141/` — reproducible experiments (`scripts/`, `results/`, generated `README.md`); `exp_opt/exp_opt2/fastcore/` shared speed infrastructure.
- `docs/` — model cards (`MODEL_CARD_12GB.md`, `MODEL_CARD_16GB.md`) and [`HISTORY.md`](docs/HISTORY.md) (Phase 1–11A index + older tables).
- Nemotron modules: `welq/models/nemotron_h.py`, `welq/quant/{col128_quant,nemotron_packed}.py`, `welq/codebooks/col128.py`, `welq/engine/{nemotron_engine,nemotron_prefill,nemotron_cli}.py`, `welq/kernels/nemotron_decode.hip`; `tests/` fast + GPU regression tests.

## Evaluation protocol

- **Quality:** paired 20×1024 WT2/C4/LAMBADA (Qwen3-8B), frozen Mia-11 160 conv / 116,007 tokens (Qwen4), frozen 11-domain 55 conv / 34,089 assistant tokens (Nemotron) vs cached BF16 teacher logprobs, fixed byte ceilings.
- **Engine gates:** exact-FP32 parity, graph-vs-eager max|diff|=0, heated K=0 throughput/VRAM, BF16 prefill, 128K INT4 NIAH, warmed SSE TTFT, 0 private/spills across compiled HIP functions.

## Status and honest limitations

- **Latest:** exp141 Phase 11C closeout is an **honest quality miss**: Mean KL **0.022452** / Median **0.002026** / Top-1 **95.421%** and **5/11** domain wins vs SC H5 (quality gate MISS); bytes **12,953,279,876 <= 12,954,361,172 PASS**; parity 128/128 greedy but strict cos miss; K=0 speed miss; prefill **2173.42/3187.51 tok/s PASS**; warm SSE TTFT **245.9 ms PASS**; 128K NIAH 2/3; 107 HIP 0 spills PASS; protected unchanged; exp139 checkpoint retained (cleanup not run), disk free 55.21 GiB.
- Protected assets: v127/v128 snapshots (47/47 files incl. Engram-v2 + INT6 lm_head), `mtp_welq.pt`, `vision_welq.pt`, Muse checkpoints, v95 unchanged; all release decisions use end-to-end paired eval, not H-proxy SQNR.
- Historical Phase 1–11A details and older Qwen3/Qwen4 benchmark tables are in [`docs/HISTORY.md`](docs/HISTORY.md).

## License

AGPL-3.0 — see `LICENSE`.
