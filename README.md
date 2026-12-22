# Wavefront Entangled Lattice Quantisation (WELQ) for LLMs

## Why WELQ?

- **One 16 GB consumer GPU.** Strictly-packed ~2.0–3.0 bpw checkpoints with native gfx1201 (RX 9070 XT) HIP decode kernels; no CPU fallback in the hot path.
- **Packed and verified.** Multi-BPW Col256/Col128 trellis codecs, `bit_error == 0.0`, zero-pickle `safetensors` checkpoints with `SHA256SUMS`, and exact-FP32 engine parity.
- **Full-stack inference.** Single-launch `hipGraphExec_t` decode, BF16 prefill, 128K/256K INT4 KV, shared multimodal vision, MTP/DFlash speculative decoding, OpenAI-compatible SSE.
- **Reproducible evidence.** Every benchmark table is generated from `results/*.jsonl` with parity/gate assertions; honest misses are documented alongside wins (145 experiments, history in [`docs/HISTORY.md`](docs/HISTORY.md)).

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
| **Qwen3-4B WELQ QUANTIZER V2** (exp144) | 36L dense Col256 at exact 2.25 bpw/layer (`28,385,280` B); 36/36 bit_error 0; slack 703,504 B | **Mean KL 0.176092 / Median 0.002208 / Top-1 89.314%** | fast 0.209093 / hq 0.185549; Stage3 block-scale cut 5.13% (>=5), fast->ultra 15.78% (>=12) | same frozen 4-domain 16,059-token Qwen3 eval; Cascade3 tail polish 0.022448 vs 0.022452 | zero extra Stage3 bytes; 36/36 layers, audit/pytest PASS |
| **Nemotron-Cascade-3-30B-A3B** (WELQ 3.0 bpw, exp141) | 52L hybrid Mamba-2/MoE/GQA; `12,953,279,876` B <= 12,954,361,172 B | **KL 0.022452 / Top-1 95.421%** | vs Honkware SC H5 0.023591/95.556%; EXL3 3.0bpw 0.036521; domain wins 5/11 vs SC, 11/11 vs EXL3; gate **MISS** | K=0 **120.65/118.89/114.75 tok/s** @128/2K/8K; prefill **2173.42/3187.51 tok/s**; warm SSE TTFT **246 ms** | 128K INT4 NIAH **2/3**; peak **14.419 GiB** |
| **Qwen4-35B-A3B 12GB** (`v128`, exp128) | 40L MoE + Engram-v2; 12 GB tier | **KL 0.072341 / Top-1 93.612%** | Mia EXL3-v2-12GB 0.088267/93.016%; **18.04% lower KL**, 11/11 domain wins | K=0 123.32/118.45/117.45 tok/s @128/2K/8K; chunk256 prefill 1589.8/1621.5 tok/s @2K/8K | 256K INT4 NIAH 3/3; 11.13–12.17 GiB |
| **Qwen4-35B-A3B 16GB** (`v127`, exp127) | 40L MoE + Engram-v2; 16 GB tier | **KL 0.047503 / Top-1 94.962%** | Mia EXL3-v2-16GB 0.058186/94.466%; **18.36% lower KL**, 11/11 domain wins | K=0 120.90/116.58/115.03 tok/s @128/2K/8K; prefill 1566/1612 tok/s @2K/8K | 128K INT4 NIAH 3/3; 14.69 GiB |
| **Muse-Glimmer-1.5-30B** (WELQ 2.5 bpw, exp142) | 52L dense + DFlash-2 | **KL 0.091895 / Top-1 92.720%** (exp138b teacher eval) | Honkware EXL3 2.5bpw 0.103197/92.568%; 10/11 domain KL wins | K=0 **41.46/41.08/40.77 tok/s** @128/2K/8K; chunked prefill 1285/1068 tok/s | 64K INT4 11.89 GiB; TTFT **359.561 ms** |
| **Offload subsystem** (exp143, v127) | 6/8 GiB pcie/hybrid/disk caches | 128/128 exact greedy x12 configs; Cascade 64/64 | full-VRAM parity max|d| <= 0.00144 | pcie adaptive **78.17/54.02 tok/s** @8/6 GiB ctx2048; hybrid 6 GiB **54.34** > 54.02 | peak <= budget; head-alias saves **1.30 GiB**; eng growth **0.004 MiB** |

Measured on RX 9070 XT / gfx1201 (16 GB). Full tables and gate evidence: `exp_opt/exp_opt142/README.md`, `exp_opt/exp_opt141/README.md`, `docs/MODEL_CARD_12GB.md`, `docs/MODEL_CARD_16GB.md`, and `docs/HISTORY.md`.

## Latest result — Phase 13A (exp144, WELQ QUANTIZER V2)

- **Pipeline:** production `welq/quant/{config,self_cal,allocator,quantizer,scale_tune}.py` + `welq quantize --mode fast|hq|ultra`; frozen 4-domain Qwen3-4B eval (16,059 assistant tokens, 24 convs) with BF16 teacher logprobs; `cal_sc` 196,608 tokens (87.5% on-policy windows, zero-leakage); cal_bal off-policy 131,072.
- **Quality at exact 2.25 bpw/layer ceiling:** fast KL 0.209093 / med 0.002253 / Top-1 89.103%; hq 0.185549 / 0.002226 / 89.252%; hq+BlockScale 0.176030 / 0.002191 / 89.302%; **ultra 0.176092 / 0.002208 / 89.314%**; Stage3 cut 5.13% (>=5), fast->ultra 15.78% (>=12).
- **Byte/integrity/Stage3:** exact layer ceiling `28,385,280` B; total layer bytes `1,021,166,576`; max layer slack `131,044` B; 36/36 bit_error 0; Stage3 block-scale `216` steps + tail polish `250` steps with 0 extra tensor/file bytes and 0 format change.
- **Col128/Cascade proofs:** Col128 T=64 on 2 layers zero extra bytes, bit_error 0, block MSE cut 26.45% (probe 16.61%); Cascade3 full-cache mean-KL cut `0.02%` (baseline 0.022452 -> 0.022448; top-1 95.421% -> 95.430%), scratch deleted/original unchanged.
- **Audit/cleanup:** source audit PASS (0 forbidden imports/sys.path patches/xseg, 0 HIP kernel edits); protected 12/12 tags unchanged; pytest 75 passed/0 failed; disk free 81.7586 GiB (>=78); temp Qwen3 hf_cache and quant work dirs removed.

## How it works

- **Qwen4 codec/quant:** Col256 `V2` `TB_circ` (32-step), rates 2.0/2.5/3.0/4.0 bpw, `bit_error == 0.0`; zero-leakage 4-bucket `cal_bal_qwen4`, equal-bucket Hessians (`H_seq = 0.8 H_q + 0.2 H_t`), min-max fairness allocation vs Mia byte ceilings.
- **Nemotron-Cascade-3 (exp141):** INT8 LDLQ+BCD spine/shared, WELQ Col128 `T=64` routed experts `{2.25,2.5,2.75,3.0,3.5}` bpw (P4aB16), source-balanced `cal_mix_nemotron` + `cal_sc512_nemotron` zero-leakage calibration, per-expert routed Hessians for up+down, exact Lagrangian byte allocation; high-fidelity 5.0 bpw lm_head (Col128 4.0 + H-weighted 1-bit residual); native gfx1201 graph engine (Mamba-2 conv/SSM, GQA attention, router top-6, hash+LUT Col128 GEMV, BF16 fused-Hadamard prefill + 128K INT4 KV).
- **Muse-Glimmer (exp142):** WELQ 2.5bpw dense 52L + DFlash-2 assistant; row/dual LDS64 direct GEMV, WMMA split-KV attention, persistent-KV graphed draft; exact-FP32 parity path retained; MR8/MR16/DFlash speed closeout remains an honest miss.
- **WELQ QUANTIZER V2 (exp144):** `welq quantize --mode fast|hq|ultra`; P2B16/P4aB16 Col256/Col128 TB_circ (32-step), cold-floor lagrangian true-MSE allocator, on-policy self-cal, Stage3 scale/norm tuning + logit-KL tail polish with zero extra bytes; exact per-layer 2.25 bpw ceiling.
- **Engine:** pure native gfx1201 HIP kernels for B=1 decode in one `hipGraphExec_t` (dynamic pos/KV, bf16/fp8/int4 KV, chunked prefill, Qwen4 vision + mRoPE, Qwen4/Muse/Nemotron dispatch), zero-pickle `welq convert|pull` safetensors and `welq serve`.

## Repository layout

- `welq/` — production package (`quant/`, `codebooks/`, `kernels/`, `models/`, `eval/`, `engine/`, `cli.py`, `server.py`).
- `exp_opt/exp_opt1` … `exp_opt/exp_opt144/` — reproducible experiments (`scripts/`, `results/`, generated `README.md`); `exp_opt/exp_opt2/fastcore/` shared speed infrastructure.
- `docs/` — model cards (`MODEL_CARD_12GB.md`, `MODEL_CARD_16GB.md`) and [`HISTORY.md`](docs/HISTORY.md) (Phase 1–11A index + older tables).
- Nemotron modules: `welq/models/nemotron_h.py`, `welq/quant/{col128_quant,nemotron_packed}.py`, `welq/codebooks/col128.py`, `welq/engine/{nemotron_engine,nemotron_prefill,nemotron_cli}.py`, `welq/kernels/nemotron_decode.hip`; Muse modules: `welq/engine/muse_engine.py`, `welq/kernels/{gemv_col256,muse_decode,muse_mr,muse_wmma}.hip`; `tests/` fast + GPU regression tests.

## Evaluation protocol

- **Quality:** paired 20×1024 WT2/C4/LAMBADA (Qwen3-8B), frozen Mia-11 160 conv / 116,007 tokens (Qwen4), frozen 11-domain 55 conv assistant tokens (Nemotron); cached-teacher KL / Top-1 / paired PPL; end-to-end eval is the decision metric.
- **Engine gates:** exact-FP32 parity, graph-vs-eager max|diff|=0, heated K=0 throughput/VRAM, BF16 prefill, 128K INT4 NIAH, warmed SSE TTFT, 0 private/spills across compiled HIP functions.

## Status and honest limitations

- **Latest (exp144):** WELQ QUANTIZER V2 all gates PASS: exact 2.25 bpw/layer ceiling and <=2 MB slack all modes; 36/36 bit_error 0; strict ultra < hq < fast Mean/Median KL and ultra > hq > fast Top-1%; Stage3 cut >=5%, fast->ultra >=12%; Col128 2-layer proof and non-destructive Cascade3 tail polish zero-extra-bytes proofs; source/protected/pytest PASS; disk free 79.442 GiB.
- Protected assets: v127/v128 snapshots (47/47 files incl. Engram-v2 + INT6 lm_head), `mtp_welq.pt`, `vision_welq.pt`, Muse checkpoints, v95 and exp141 Cascade-3 anchor unchanged; all release decisions use end-to-end paired eval, not H-proxy SQNR.
- Historical Phase 1–11A details and older Qwen3/Qwen4 benchmark tables are in [`docs/HISTORY.md`](docs/HISTORY.md).

## License

AGPL-3.0 — see `LICENSE`.
