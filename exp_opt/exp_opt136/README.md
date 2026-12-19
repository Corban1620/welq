# exp136 — Phase 8E: Pure-BF16 Chunked Prefill Acceleration

Prefill-only pure-BF16 path on `welq/engine/qwen4_prefill.py` + `welq/kernels/gemv_col256.hip`
(no checkpoint/quantization edits; protected assets unchanged). Every dense/MoE/attention
GEMM uses BF16 hi+lo pair dequantization and FP32-accumulated BF16 GEMMs; no FP16 activation
downcasts. All tables below are generated from `exp_opt/exp_opt136/results/*.jsonl` by
`scripts/make_tables136.py` with exact cell-parity assertions. **Gates: ALL-GREEN PASS.**

## Summary
- **Step 1 parity:** strict prefill-vs-decode parity PASS on v127 & v128 at T=128 and T=2,048
  for chunk=256 and locked chunk=512 (cos >= 0.9999, rel L2 <= 0.005, 32/32 greedy); chunk256 vs
  chunk512 bit-equal on all four cases.
- **Step 1 profile (v127, chunk=512):** unprofiled 2K wall **1269.1 -> 877.2 ms**
  (1613.7 -> 2334.8 tok/s); 8K wall
  **4719.2 -> 2998.9 ms**
  (1735.9 -> 2731.6 tok/s).
- **Step 2 heated prefill:** v127 **2334.4 / 2732.7 tok/s** at 2K/8K
  (>=2300 / >=2400), v128 **2394.2 / 2760.8 tok/s**;
  v127 peak reserved **14.3633 GiB** @8K (<=14.5); 32K int4 v127/v128
  **13.7910 / 12.1016 GiB** (<=15.0); v127 128K int4 NIAH exact,
  peak reserved **14.5000 GiB** (<=15.0).
- **Regression / audit:** exp135 T0.6 hybrid **169.63 / 180.52 emitted tok/s**
  (>=167/172); B=4 ctx128 **319.2 / 322.3 tok/s**
  (>=318, regression -0.67% / 0.21%);
  22-token native path **163.4 ms** (<=185);
  22-token live SSE TTFT **167.7 ms** (<=190); multimodal QA 3/3 both ckpts; PrefixStateCache
  8K->+128 32/32 both ckpts; HIP audit **706 functions, 0 private / 0 spills**;
  pytest **32 passed, 0 failed** (28 fast + 4 GPU);
  0 forbidden runtime imports; pure-BF16 source audit PASS; disk free 4.127 GiB.

## Implementation highlights
- `qwen4_prefill.py`: pure-BF16 hi+lo pair dequant + 3-term/stacked BF16 GEMMs with FP32 accumulation;
  transposed dense layout for large outputs; MoE low-count expert direct packed-weight decode pairs;
  fused GDN conv/prep/triangular solve/state loop/post; paired-head QSA bf16 KV mode; fused HC
  RMSNorm + inject-add and chunk-local MLP HC fusion; cached static MoE metadata and single-sort
  active/low assignment partitioning; 22-token short-prompt native decode fast path retained.
- `gemv_col256.hip`: batched BF16 pair dequant, block MoE GEMM/epilogues, low-count pair GEMV/scatter,
  GDN/QSA fused kernels and HC/attention fusion kernels; audit compiled with
  `-Rpass-analysis=kernel-resource-usage` (0 spills/private across all functions).
- Parity-locked hybrid HC: exact FP32 down projection (260 rows) + BF16 pair up projection.
- Memory control for long contexts: smaller slab cap/padded rows + segmented 1K-token resume
  prefill keeps v127 within 15.0 GiB at 32K/128K; scripts set `PYTORCH_CUDA_ALLOC_CONF=""` before
  engine import and no expandable_segments.

## Step 1 — v127 before/after prefill component profile (ms, chunk=512)

| ckpt | phase | ctx | Dense ms | MoE Dequant ms | MoE GEMM ms | GDN ms | QSA ms | Overhead ms | profile wall ms | unprofiled wall ms | unprofiled tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v127 | before | 2048 | 349.22 | 144.69 | 664.05 | 290.75 | 96.90 | 0.00 | 1545.61 | 1269.12 | 1613.7 |
| v127 | before | 8192 | 1397.61 | 173.13 | 1455.05 | 1154.81 | 908.65 | 0.00 | 5089.25 | 4719.23 | 1735.9 |
| v127 | after | 2048 | 332.60 | 43.53 | 426.32 | 81.67 | 55.72 | 0.00 | 939.85 | 877.15 | 2334.8 |
| v127 | after | 8192 | 1269.42 | 65.35 | 1027.23 | 329.46 | 382.90 | 0.00 | 3074.37 | 2998.95 | 2731.6 |

## Step 1 — strict prefill-vs-decode parity (fp32 KV)

| ckpt | ctx | chunk | cos sim | rel L2 | greedy next-token | status |
| --- | --- | --- | --- | --- | --- | --- |
| v127 | 128 | 256 | 1.00000000 | 0.00002097 | 32/32 | PASS |
| v127 | 128 | 512 | 1.00000000 | 0.00002097 | 32/32 | PASS |
| v127 | 2048 | 256 | 0.99999940 | 0.00111385 | 32/32 | PASS |
| v127 | 2048 | 512 | 0.99999940 | 0.00111385 | 32/32 | PASS |
| v128 | 128 | 256 | 0.99999988 | 0.00040349 | 32/32 | PASS |
| v128 | 128 | 512 | 0.99999988 | 0.00040349 | 32/32 | PASS |
| v128 | 2048 | 256 | 0.99998939 | 0.00461383 | 32/32 | PASS |
| v128 | 2048 | 512 | 0.99998939 | 0.00461383 | 32/32 | PASS |

### chunk=256 vs chunk=512 equivalence

| ckpt | ctx | chunk equivalence | max abs | greedy next-token | bit equal | status |
| --- | --- | --- | --- | --- | --- | --- |
| v127 | 128 | 256 vs 512 | 0.000000 | 32/32 | YES | PASS |
| v127 | 2048 | 256 vs 512 | 0.000000 | 32/32 | YES | PASS |
| v128 | 128 | 256 vs 512 | 0.000000 | 32/32 | YES | PASS |
| v128 | 2048 | 256 vs 512 | 0.000000 | 32/32 | YES | PASS |

## Step 2–3 — heated prefill speed, parity, VRAM and NIAH

| ckpt | ctx | KV | chunk/seg | tok/s | target tok/s | peak reserved GiB | VRAM limit GiB | NIAH | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v127 | 2048 | bf16 | 512/- | 2334.4 | 2300.0 | 14.1133 | 14.5 | - | PASS |
| v127 | 8192 | bf16 | 512/- | 2732.7 | 2400.0 | 14.3633 | 14.5 | - | PASS |
| v128 | 2048 | bf16 | 512/- | 2394.2 | 2300.0 | 12.5215 | 14.5 | - | PASS |
| v128 | 8192 | bf16 | 512/- | 2760.8 | 2400.0 | 12.7715 | 14.5 | - | PASS |
| v127 | 32768 | int4 | 512/1024 | 1682.2 | - | 13.7910 | 15.0 | - | PASS |
| v128 | 32768 | int4 | 512/1024 | 1749.7 | - | 12.1016 | 15.0 | - | PASS |
| v127 | 131072 | int4 | 512/1024 | 1574.3 | - | 14.5000 | 15.0 | NIAH exact | PASS |

## HIP kernel resource audit (`-Rpass-analysis=kernel-resource-usage`)

| HIP source | compiled functions | private >0 | VGPR/SGPR spills | source sha256 (12) | status |
| --- | --- | --- | --- | --- | --- |
| gemv_col256.hip | 382 | 0 | 0 | 90ef2cb75790 | PASS |
| qwen4_decode.hip | 324 | 0 | 0 | 8cc66cdf1e93 | PASS |
| **total** | 706 | 0 | 0 | - | PASS |

## Regression, serving, multimodal, prefix-cache, pytest and source gates

| gate | result | threshold | status |
| --- | --- | --- | --- |
| decode T=0.6 hybrid v127 | 169.63 emitted tok/s (166.71 requested), acc 73.12%, tau 3.002 | >=167.0 tok/s | PASS |
| decode T=0.6 hybrid v128 | 180.52 emitted tok/s (177.05 requested), acc 75.21%, tau 3.084 | >=172.0 tok/s | PASS |
| B=4 ctx128 replicated v127 | 319.2 tok/s (-0.67% vs exp134 321.4) | >=318 tok/s, >=-1% | PASS |
| B=4 ctx128 replicated v128 | 322.3 tok/s (0.21% vs exp134 321.6) | >=318 tok/s, >=-1% | PASS |
| short T=22 native path v127 | 163.4 ms, max_abs 0.0 | <=185 ms, bit-identical | PASS |
| short T=48 native path v127 | 356.0 ms, max_abs 0.0 | native path bit-identical | PASS |
| short T=22 native path v128 | 160.2 ms, max_abs 0.0 | <=185 ms, bit-identical | PASS |
| short T=48 native path v128 | 348.6 ms, max_abs 0.0 | native path bit-identical | PASS |
| welq serve 22-token SSE TTFT | 167.74 ms (prompt 22 tok); live SSE 64 toks status 200 | <=190 ms & SSE PASS | PASS |
| multimodal QA v127 | 3/3 images, peak 14.234 GiB | 3/3 QA | PASS |
| multimodal QA v128 | 3/3 images, peak 13.002 GiB | 3/3 QA | PASS |
| PrefixStateCache 8K->+128 v127 | 32/32 greedy, cos 0.99999988, rel 0.00000000 | 32/32 exact | PASS |
| PrefixStateCache 8K->+128 v128 | 32/32 greedy, cos 1.00000000, rel 0.00000000 | 32/32 exact | PASS |
| pytest fast + GPU | 28 fast + 4 GPU passed, 0 failed (1.26s fast) | 100% pass, fast <30s | PASS |
| source audit / disk | 44 files, 0 forbidden, pure_bf16=True, free 4.127 GiB | 0 forbidden imports / pure-BF16 | PASS |

## Protected assets (unchanged)

| protected asset | bytes/state | gate | status |
| --- | --- | --- | --- |
| v113 | 1742165501 B md5 92dadb945c5f714ed405a3332179406d | unchanged | PASS |
| v95 | 1742135475 B md5 d61571d4b6bd044944ffb57624b7d65d | unchanged | PASS |
| mtp_welq | 452803836 B md5 3daf20e4f3618781fcfceda39dbce2e9 | unchanged | PASS |
| vision_welq | 893244337 B md5 23db3f26649d4aed0485fa40c8f5e43e | unchanged | PASS |
| v127 | 47 files / 23852860932 B | byte/mtime snapshot | PASS |
| v128 | 47 files / 21839502200 B | byte/mtime snapshot | PASS |
| v125 | 47 files / 23852612786 B | byte/mtime snapshot | PASS |
| v121 | 48 files / 9880105810 B | byte/mtime snapshot | PASS |
| v118 | 48 files / 9878130047 B | byte/mtime snapshot | PASS |
| v123 | 48 files / 11893312491 B | byte/mtime snapshot | PASS |

Reproduce: scripts in `exp_opt/exp_opt136/scripts/` (`step1_parity136.py`, `step1_profile136.py`,
`step2_bench136.py`, `step2_mm136.py`, `step2_prefix136.py`, `step2_kernel_audit136.py`,
`step3_decode136.py`, `step3_server136.py`, `step3_pytest136.py`, `step3_source_audit136.py`,
`protected_md5_136.py`, `make_tables136.py`).
