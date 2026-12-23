# Wavefront Entangled Lattice Quantisation (WELQ) for LLMs

## Why WELQ?

- **One 16 GB consumer GPU.** Strictly-packed ~2.0–3.0 bpw checkpoints with native gfx1201 (RX 9070 XT) HIP decode kernels; no CPU fallback in the hot path.
- **Packed and verified.** Multi-BPW Col256/Col128 trellis codecs, `bit_error == 0.0`, zero-pickle `safetensors` checkpoints with `SHA256SUMS`, and exact-FP32 engine parity.
- **Full-stack inference.** Single-launch `hipGraphExec_t` decode, BF16 prefill, 128K–1M tiered INT4 KV, shared multimodal vision, MTP/DFlash speculative decoding, OpenAI-compatible SSE.
- **Reproducible evidence.** Every benchmark table is generated from `results/*.jsonl` with parity/gate assertions; honest misses are documented alongside wins (148 experiments, history in [`docs/HISTORY.md`](docs/HISTORY.md)).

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
| **DSpine2 draft + tiered KV** (exp145, v127) | Packed 4.0 bpw draft `411,741,941` B = 0.3835 GiB (<=0.45; 102 packed + 142 exact, `bit_error=0`); tiered pinned-host KV + <=12 MiB staging | 384/384 greedy lossless fixed+adaptive; MC TV 0.0066 / top-5 0.0031; 32K tiered parity 64/64 exact | vs DFlash-2: 256K tau 2.50/tok 40.2 > 2.27/36.6; 1M tau 6.00/53.6 > 2.40/26.3; 512K tok 30.6>29.5 but tau 2.00<2.17 | draft 9.99 ms/block (2.2 gate MISS); Overall 114.3 tok/s (195 gate MISS), Code-Edit 120.7 (280 MISS); SSE TTFT 149 ms; 1M NIAH PASS <=15.11 GiB |
| **Muse-Glimmer engine closeout** (exp148) | Frozen 2.5bpw Muse + 4.0bpw assistant; zero downloads/copies; WMMA MR=2..16 attention; MRMAX=16 | K0 exact-FP32 parity 256/256; MR8 40/40; MR16 64/64; DFlash lossless 256/256 M8/M16/DSpark; MC TV 0.0 | Honkware 46.27/45.74 vs WELQ K=0 40.9/40.5/40.4 tok/s (MISS); MR8 37.4/38.4 ms @128/2K (2K attn 16.4->3.0ms); DFlash draft 15.2ms (<=5.5 MISS); effective best 92.0 req/100.6 emit Overall, 103 Coding (>=115/150 MISS) | Peak 10.91 GiB; 64K INT4 9.00 GiB; SSE TTFT 368.3ms (>350 MISS); cross-model regression <=0.3%; 948 HIP funcs 0 spills; 369 GiB free |
| **DSpine2-b8 INT8 + GPU-mirror KV** (exp147, v127) | Packed INT8 draft `685,283,424` B = **0.6382 GiB** (<=0.65; 120 quant + 124 exact, zero-pickle); real GPU sink+recent INT4 mirror (up to 256K-token ring) | BF16-source 16 real steps min cos **0.998545** / **15/16** exact rows (exp145 .791/0); 384/384 greedy fixed+adaptive; MC TV **0.01139**; 32K mirror max|d|=0 / 64/64 K0+DSpine | INT8 draft multi-domain 11.34 ms / 111.3 tok/s (exp145 9.97 ms / 114.3 -> slower, draft <=2.2ms MISS) | Qwen 32K prefill **2663 tok/s** (+28.9% vs 2065; 8K/32K >=3600/3000 MISS); Nemo 2K/8K ring 245.8/274.6 tok/s (>=650 MISS); server SSE TTFT **148.9 ms** | Ultra-long NIAH **9/9 PASS**, peak **15.12 GiB** <=15.6; sparse DDR5 miss 43.3% (512K k0 PASS) but 65-80% at 512K drafts/1M (MISS) |
| **Offload subsystem** (exp143, v127) | 6/8 GiB pcie/hybrid/disk caches | 128/128 exact greedy x12 configs; Cascade 64/64 | full-VRAM parity max|d| <= 0.00144 | pcie adaptive **78.17/54.02 tok/s** @8/6 GiB ctx2048; hybrid 6 GiB **54.34** > 54.02 | peak <= budget; head-alias saves **1.30 GiB**; eng growth **0.004 MiB** |
| **NemoChonk-Nano-95B-A7B** (WELQ text, exp146) | 40L (32 GDP + 8 SparseMQA; 4 dense + 28 MoE + 8 none); `28,142,828,818` B <= `28,162,207,394` B exact abliter8 text ceilings; 40/40 bit_error 0, 431 repack checks, zero-pickle | **Mean KL 0.66191 / Median 0.05011 / Top-1 78.544%** (38 conv, 21,267 assistant tok); WT2 median 0.02131 / PPL 6.547 | abliter8-ai EXL3 2.18bpw 0.85454 / 0.07665 / 75.478%, WT2 0.04330 / 6.983; 4/4 domain KL wins; honest in-domain PPL 68.459 vs 67.524 | `--offload hybrid` **27.4 / 27.1 tok/s** @ctx128/2048 (adaptive hit 91.1% / 94.5%); 2K prefill **301.5 tok/s**; 32K INT4 NIAH PASS | peak VRAM 12.75 / 14.39 GiB (NIAH 15.17); RSS 23.9 GiB; SSE PASS; 64/64 FP32 parity min cos 0.99999982 |

Measured on RX 9070 XT / gfx1201 (16 GB). Full tables and gate evidence: `exp_opt/exp_opt146/README.md`, `exp_opt/exp_opt145/README.md`, `exp_opt/exp_opt142/README.md`, `exp_opt/exp_opt141/README.md`, `docs/MODEL_CARD_12GB.md`, `docs/MODEL_CARD_16GB.md`, and `docs/HISTORY.md`.

## Latest results — exp148 (Phase 10D), exp147 (Phase 15A), exp146 (Phase 14A), exp145 (Phase 9B) and exp144 (Phase 13A)

- **Phase 10D (exp148, Muse-Glimmer 30B engine speed):** `welq/kernels/muse_wmma.hip` adds wave32 WMMA MR=2..16 attention (`qprep_mr`/`split_staged_mr`/`combine_mr`); `welq/engine/muse_engine.py` MRMAX=16 with unified-cache verify attention; `welq/engine/muse_dflash2.py` supports max_draft up to 15 (M8/M16/DSpark). MR8 GPU 51.0 -> 37.4 ms @2K (attention 16.4 -> 3.0 ms); MR8 40/40 and MR16 64/64 exact parity; exact-FP32 K0 256/256 min cos 0.9999976; DFlash lossless 256/256 x4 modes + MC TV 0.0; 948 compiled HIP functions 0 private/spills; pytest 94 passed/19 skipped; protected 14/14; cross-model regression Qwen4 K0 0.29%/B4 0.23%, Cascade3 0.02%, Nemo faster; runtime peak 10.91 GiB, 64K INT4 9.00 GiB; disk 369 GiB.
- **Honest exp148 misses:** K0 40.9/40.5/40.4 tok/s vs targets 46.5/45.8/44.5 (Honkware 46.27/45.74 not beaten); MR8/MR16 verify 37.4/66.8-68.7 ms vs <=23/26; MR16 attention delta 1.78 ms >1.5 and 8K 6.04 ms >2.5; DFlash draft 15.2/15.4 ms vs <=5.0/5.5; effective throughput best 92.0 req / 100.6 emit Overall and 103 Coding vs >=115 Overall/150 Coding; warmed SSE TTFT 368.3 ms >350 by 18.3 ms.
- **Phase 15A (exp147, v127):** DSpine2-b8 per-channel/group-128 INT8 draft artifact `685,283,424` B = 0.6382 GiB (120 quantized + 124 exact tensors, `rel_l2 0.005996`, zero-pickle; `work/dspine2_welq_int8`); WMMA INT8 kernel `welq/kernels/dspine2_int8.hip`; BF16-source 16 real-context steps min cos **0.998545** / **15/16** exact rows PASS; greedy lossless **384/384** fixed+adaptive; sampled `N=2000` T=1.0 top_p=0.95 MC TV **0.01139** / top-5 max err 0.00610 / 0 fallbacks PASS.
- **exp147 tiered mirror + ultra-long:** real GPU sink+recent INT4 mirror (`welq/engine/qwen4_kv_tiered.py` `TieredKVMirror` + `welq/kernels/tiered_kv.hip` mirror staging/attention/decode); 32K parity max|d|=0.0 and 64/64 K0+DSpine for 1.0/0.5/0.25; 512K k0 ring 43.3% sparse miss (<60 PASS), but 16 GB VRAM forces 0.35 ring for 512K drafts (65-71% miss) and 0.14-0.21 at 1M (75.6-80.4%), honest **miss<60% gate FAIL**; NIAH **9/9 PASS**, peak alloc/res max 14.71/15.12 GiB <=15.6 PASS; host-pinned embed + 8-chunk INT6 lm_head streaming frees ~1.3 GiB.
- **exp147 prefill/server/audits:** Qwen chunk8192+head-alias prefill 32K **2663 tok/s** (+28.9% over exp145 2065.5), 8K 2719 (~flat), both below >=3000/>=3600 targets (honest MISS); Qwen 32-token prefill parity 32/32 both 8K/32K; Nemo ring prefill 2K 245.8 (+1.8%) / 8K 274.6 (-15%) vs no-ring, >=650 target MISS, 32-token parity 32/32 both; server SSE warmed TTFT **148.863 ms** <=180 PASS; 434 compiled HIP fn 0 private/spills, source audit PASS (100 py, 2 streams), pytest 90 passed/18 skipped, protected 13/13 unchanged, BF16 cleaned, disk free >=48 GiB.
- **Phase 14A (exp146, NemoChonk-Nano-95B-A7B):** full 40-layer WELQ text checkpoint under exact abliter8-ai 2.18bpw per-bucket ceilings (dense WELQ/int8/int6 + MoE experts WELQ 2.0/2.5/3.0, H-weighted allocation); native gfx1201 GDP/SparseMQA/WELQ/int8/int6 engine with exp143 `--offload hybrid`; new `welq/engine/nemochonk_{engine,kernels,cli,server}.py`, `welq/models/nemochonk.py`, `welq/quant/nemochonk_packed.py`, `welq/kernels/nemochonk_decode.hip`.
- **Verified gates (exp146):** 40/40 `bit_error==0`, 431 repack equality, zero-pickle; exact bytes PASS all buckets; 64/64 greedy exact-FP32 parity (`min_cos 0.99999982`); decode 27.4/27.1 tok/s @ctx128/2048 (adaptive hit 91.1/94.5%), 2K prefill 301.5 tok/s, VRAM 12.75/14.39 GiB (32K INT4 NIAH PASS at 15.17 GiB), RSS 23.9 GiB; live `welq serve --offload hybrid` SSE PASS; 36 compiled HIP functions 0 private/spills; source audit PASS (1 stream); 12/12 protected tags unchanged; pytest 86 passed / 17 skipped; disk free 55 GiB.
- **Honest misses (exp146):** raw in-domain quant PPL 68.459 vs abliter8 67.524 (+1.38%; not a named gate) while Mean KL, Median KL, Top-1%, 4/4 domain KL and all WikiText-2 metrics strictly beat abliter8; 32K NIAH VRAM peak 15.17 GiB is close to the 15.2 GiB bound.
- **Phase 9B (exp145, v127) DSpine2 + tiered KV:** additive `--spec-mode dspine2` (MTP/DFlash-2/DMTP untouched); packed 4.0 bpw zero-pickle Col256 draft artifact `411,741,941` B = 0.3835 GiB (<=0.45), `bit_error=0`, 16/16 exact reference steps (implementation parity min cos 0.999995; BF16-source delta recorded separately); `--qsa-indexer-dtype fp8|bf16`, `--kv-vram-fraction 1.0/0.5/0.25`, `--prefill-head-alias` host embed+lm_head staging.
- **Verified gates:** greedy 384/384 both fixed M=8 and DSpark adaptive; sampled `N=2000` T=1.0 top_p=0.95 MC TV 0.006625/top-5 0.003081/0 fallbacks; ctx32K tiered-vs-dense max|d|=0.0 and 64/64 K0+DSpine2 for fp32/fp8/bf16; ultra-long 256K/512K/1M NIAH 9/9 PASS, peak 15.13 GiB; server SSE 200 OK warmed TTFT 148.9 ms / 78.0 tok/s; 413 HIP functions 0 private/spills; 12/12 protected tags unchanged; pytest 80 passed/16 skipped; source audit PASS; disk free 81.33 GiB after deleting downloaded BF16 shards.
- **Honest misses (exp145):** graphed draft 9.99 ms/block (<=2.2 target); DSpine Overall 114.3 tok/s (>=195 target) and Code-Edit 120.7 (>=280), so DSpine loses Overall tok/s to DFlash-2 despite +0.054 tau (wins Tools/JSON tok/s 129.8>126.0 in adaptive mode); 512K DSpine tau 2.00<2.17 (tok/s 30.6>29.5 wins); tiered sparse reads all report 100% host DDR5 hit because no GPU sink/recent mirror is implemented; host-pinned KV + <=12 MiB staging only.
- **Phase 13A (exp144, Qwen3-4B QUANTIZER V2):** exact 2.25 bpw/layer ceiling (max slack 131,044 B), 36/36 bit_error 0, ultra KL 0.176092 / Top-1 89.314% vs hq 0.185549 and fast 0.209093; Stage3 cut 5.13% and fast->ultra 15.78%; Col128/Cascade3 zero-extra-byte proofs; audit/pytest PASS.

## How it works

- **Qwen4 codec/quant:** Col256 `V2` `TB_circ` (32-step), rates 2.0/2.5/3.0/4.0 bpw, `bit_error == 0.0`; zero-leakage 4-bucket `cal_bal_qwen4`, equal-bucket Hessians (`H_seq = 0.8 H_q + 0.2 H_t`), min-max fairness allocation vs Mia byte ceilings.
- **Nemotron-Cascade-3 (exp141):** INT8 LDLQ+BCD spine/shared, WELQ Col128 `T=64` routed experts `{2.25,2.5,2.75,3.0,3.5}` bpw (P4aB16), source-balanced `cal_mix_nemotron` + `cal_sc512_nemotron` zero-leakage calibration, per-expert routed Hessians for up+down, exact Lagrangian byte allocation; high-fidelity 5.0 bpw lm_head (Col128 4.0 + H-weighted 1-bit residual); native gfx1201 graph engine (Mamba-2 conv/SSM, GQA attention, router top-6, hash+LUT Col128 GEMV, BF16 fused-Hadamard prefill + 128K INT4 KV).
- **Muse-Glimmer (exp142):** WELQ 2.5bpw dense 52L + DFlash-2 assistant; row/dual LDS64 direct GEMV, WMMA split-KV attention, persistent-KV graphed draft; exact-FP32 parity path retained; MR8/MR16/DFlash speed closeout remains an honest miss.
- **NemoChonk (exp146):** 40L hybrid GDP/SparseMQA + dense/ShortcutMoE checkpoint loader, WELQ Col256 dense/expert GEMV (LDS64) + int8/int6 GEMV, native sparse-MQA top-k attention, int4 KV, exp143 hybrid offload (CPU-pinned embed + expert arena + adaptive GPU cache), CLI/server dispatch.
- **DSpine2 + tiered KV (exp145):** `welq/engine/{qwen4_dspine2,qwen4_dspine2_spec,dspine2_packed,dspine2_tail,qwen4_kv_tiered}.py` + `offload/head_alias.py`, `welq/kernels/tiered_kv.hip`; pinned-host int4 KV with <=12 MiB staging; host-pinned shared embed; `--spec-mode dspine2` additive.
- **WELQ QUANTIZER V2 (exp144):** `welq quantize --mode fast|hq|ultra`; P2B16/P4aB16 Col256/Col128 TB_circ (32-step), cold-floor lagrangian true-MSE allocator, on-policy self-cal, Stage3 scale/norm tuning + logit-KL tail polish with zero extra bytes; exact per-layer 2.25 bpw ceiling.
- **Engine:** pure native gfx1201 HIP kernels for B=1 decode in one `hipGraphExec_t` (dynamic pos/KV, bf16/fp8/int4 KV, chunked prefill, Qwen4 vision + mRoPE, Qwen4/Muse/Nemotron dispatch), zero-pickle `welq convert|pull` safetensors and `welq serve`.

## Repository layout

- `welq/` — production package (`quant/`, `codebooks/`, `kernels/`, `models/`, `eval/`, `engine/`, `cli.py`, `server.py`).
- `exp_opt/exp_opt1` … `exp_opt/exp_opt148/` — reproducible experiments (`scripts/`, `results/`, generated `README.md`); `exp_opt/exp_opt2/fastcore/` shared speed infrastructure.
- `docs/` — model cards (`MODEL_CARD_12GB.md`, `MODEL_CARD_16GB.md`) and [`HISTORY.md`](docs/HISTORY.md) (Phase 1–11A index + older tables).
- Nemotron modules: `welq/models/nemotron_h.py`, `welq/quant/{col128_quant,nemotron_packed}.py`, `welq/codebooks/col128.py`, `welq/engine/{nemotron_engine,nemotron_prefill,nemotron_cli}.py`, `welq/kernels/nemotron_decode.hip`; Muse modules: `welq/engine/{muse_engine,muse_prefill,muse_dflash2,muse_cli,muse_server}.py`, `welq/kernels/{gemv_col256,muse_decode,muse_mr,muse_wmma}.hip`; NemoChonk modules: `welq/engine/{nemochonk_engine,nemochonk_kernels,nemochonk_cli,nemochonk_server}.py`, `welq/kernels/nemochonk_decode.hip`, `welq/quant/nemochonk_packed.py`, `welq/models/nemochonk.py`; DSpine2 modules: `welq/engine/{dspine2_config,dspine2_kernels,dspine2_packed,dspine2_tail,qwen4_dspine2,qwen4_dspine2_spec,qwen4_kv_tiered}.py`, `welq/kernels/dspine2_int8.hip`, `welq/engine/offload/head_alias.py`, `welq/kernels/tiered_kv.hip`; `tests/` fast + GPU regression tests.

## Evaluation protocol

- **Quality:** paired 20×1024 WT2/C4/LAMBADA (Qwen3-8B), frozen Mia-11 160 conv / 116,007 tokens (Qwen4), frozen 11-domain 55 conv assistant tokens (Nemotron); cached-teacher KL / Top-1 / paired PPL; end-to-end eval is the decision metric.
- **Engine gates:** exact-FP32 parity, graph-vs-eager max|diff|=0, heated K=0 throughput/VRAM, BF16 prefill, 128K INT4 NIAH, warmed SSE TTFT, 0 private/spills across compiled HIP functions.

## Status and honest limitations

- **Latest (exp148):** parity/lossless/MC/audit/pytest/protected/cross-model regression PASS; honest **MISS** on K=0 speed vs Honkware, MR8/MR16 verify, MR16 attention delta/8K, DFlash draft/effective speed and SSE <=350 ms. Full tables `exp_opt/exp_opt148/README.md`.
- **Prior (exp145):** integrity/lossless/tiered-parity/server/audit PASS; **speed gates HONEST MISS** on DSpine draft 9.99 ms (<=2.2), Overall 114.3 tok/s (>=195), Code-Edit 120.7 (>=280), Overall tok/s vs DFlash-2, 512K tau 2.00 vs 2.17; exp144 quantizer ALL-GREEN.
- Protected assets: v127/v128 snapshots (47/47 files incl. Engram-v2 + INT6 lm_head), `mtp_welq.pt`, `vision_welq.pt`, Muse checkpoints, v95 and exp141 Cascade-3 anchor unchanged; all release decisions use end-to-end paired eval, not H-proxy SQNR.
- Historical Phase 1–11A details and older Qwen3/Qwen4 benchmark tables are in [`docs/HISTORY.md`](docs/HISTORY.md).

## License

AGPL-3.0 — see `LICENSE`.
