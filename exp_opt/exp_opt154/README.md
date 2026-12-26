# exp154 — Phase 17C: single-objective NemoChonk engine surgery (honest report)

Add-only Phase 17C on frozen `welq_nemochonk_v146` (no downloads, no Lookup/DFlash-2/other-model changes). **Anti-punt status: honest FAIL.** No pure C++/HIP 40-layer runner (`nemochonk_cpp_runner.cpp`) was implemented; `nemochonk.py`/engine decode still executes the Python per-layer loop (`python_calls_per_layer=40`), so zero-sync all-hit, contiguous host blobs, AVX2 miss pool and launch fusion were not delivered. Only VRAM cache sizing was improved (13.0 GiB budget, 512 MiB margin -> 9.094 GiB cache, 90.2–93.8% hit, 27.2 tok/s decode, 290.5 tok/s 2K prefill).

## Release gate

| Gate | Verdict | Evidence |
|---|---|---|
| `python_calls_per_layer == 0` in live decode/prefill | **FAIL** | 40 calls/token (1 per layer × 40); C++ runner implemented=False |
| 64/64 exact-FP32 decode parity | **PASS** | 64/64 mincos 0.9999998 |
| 64/64 prefill parity / 8K prefill parity | **FAIL/UNMEASURED** | only 2K prefill timed; no 8K prefill or prefill-parity record |
| K=0 decode >=75 tok/s @128/2K, >=70 @8K, >=60 @64K | **FAIL** | 27.16 / 27.02 tok/s @128/2K; 8K/64K not run |
| Warmed GPU hit >=92%; VRAM <=15.2 GiB; RSS <=28 GiB | **MIXED** | hit 90.159% @128 / 93.765% @2K; peak 15.0625 GiB; RSS 23.719 GiB |
| Prefill >=900 tok/s @2K/8K | **FAIL** | 2K 290.5 tok/s; 8K not run |
| 32K/64K INT4 NIAH / 64K prefill | **FAIL/UNMEASURED** | not run |
| 0 spills/priv across all compiled HIP functions | **PASS** | 37 functions (fetch_blobs + nemochonk_decode), 0 priv/VGPR/SGPR |
| Live server SSE loopback | **PASS** | 18 chunks; 0.0022s TTFT; lookup flag untouched |
| pytest 100% / protected 19/19 / source+disk | **PASS** | 139 passed/0 failed; protected 19 unchanged=True; free 387.72 GiB |

## Step 0 — hardware reality check (profiled decode ctx128)

| Metric | Value |
|---|---|
| Decode wall / tok/s (profiler on) | 68.988 ms / 14.5 tok/s |
| VRAM alloc / reserved / peak | 12.127 / 12.883 / 12.883 GiB |
| Offload budget / base / cache / implicit margin | 14.0 / 3.406 / 8.593 / 2.0 GiB |
| Headroom to 15.2 GiB | 2.317 GiB idle at exp153 default margin=2 GiB |
| MoE accesses / hits / misses delta | 280 / 240 / 40 (85.7% probe hit) |
| GPU-active event calls / kernel launches estimate | 10712 / 10632 (target <=280 fused) |
| RSS | 24.096 GiB |

Top-10 GPU kernels by aggregate ms:

| Kernel | GPU ms | Calls | us/call |
|---|---|---|---|
| `void dense_col256_kernel<8, 8, 10, 8, 16, 0>(unsigned int const*, float const*, float const*, f` | 6.2836 | 213 | 29.5 |
| `Memcpy HtoD (Host -> Device)` | 2.7273 | 80 | 34.09 |
| `prewht_sign_kernel(float const*, float const*, float*, int, int, int) [clone .kd]` | 2.7201 | 773 | 3.52 |
| `void nemo_lds64_row_kernel<4, 10>(unsigned int const*, float const*, float const*, float*, int,` | 2.5812 | 424 | 6.09 |
| `void nemo_lds64_epi_kernel<1>(float const*, float const*, float const*, float*, int, int) [clon` | 2.4379 | 560 | 4.35 |
| `int8_gemv_kernel(signed char const*, unsigned short const*, float const*, float*, int, int) [cl` | 2.2258 | 87 | 25.58 |
| `aten::mul` | 1.9383 | 987 | 1.96 |
| `int6_gemv_kernel(unsigned char const*, unsigned short const*, float const*, float*, int, int) [` | 1.3918 | 13 | 107.06 |
| `void at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_impl_nocast<at` | 0.9663 | 374 | 2.58 |
| `aten::mm` | 0.898 | 36 | 24.94 |

Cause of 12.1–12.9 GiB usage and exp153 cold-probe 114/280 misses: the offload cache reserves a fixed 2 GiB margin plus base workspace. Larger budgets were tested in exp154 and OOM during the forward working set (15.0/14.4/13.8 GiB budget attempts); final safe configuration is budget=13.0 GiB with margin=512 MiB (`WELQ_OFFLOAD_MARGIN_MB` env hook), giving 9.094 GiB cache and peak 15.06 GiB.

## Step 1/2 — cache fill + decode before/after

| Item | exp153 (default) | exp154 (cache tuned) | Gate |
|---|---|---|---|
| Python calls/layer | 40/token | **40/token — C++ runner NOT implemented** | 0 -> FAIL |
| Cache budget / slots | 14.0 GiB arg, margin 2 GiB, 8.57 GiB cache (server) | 13.0 GiB arg, margin 512 MiB, 9.094 GiB cache; slots {'0': 1193, '1': 4255, '2': 464, '3': 1, '4': 1, '5': 1, '6': 1} | fill ~14.4–14.8 -> partial |
| Decode ctx128 | 26.18 tok/s | 27.16 tok/s (36.81 ms), hit 90.159% | >=75 -> FAIL |
| Decode ctx2048 | 26.54 tok/s | 27.02 tok/s (37.01 ms), hit 93.765% | >=75 -> FAIL |
| Decode ctx8K / 64K INT4 | not measured | not measured | FAIL |
| Peak VRAM / RSS | 14.68 / 23.87 GiB | 15.0625 / 23.719 GiB | <=15.2 / <=28 PASS |
| Exact-FP32 64-token parity | 64/64 | 64/64 mincos 0.9999998 | PASS |

Not delivered: contiguous per-expert host blobs, mapped-host `fetch_blobs_kernel` integration, zero-spill AVX2 miss pool, zero-sync all-hit path, `pcie_frac` sweep, fused resident MoE launches, `nemochonk_cpp_runner.cpp`.

## Step 3 — single-pass prefill before/after

| Item | exp153 | exp154 | Gate |
|---|---|---|---|
| 2K prefill tok/s | 248.8 | 290.5 (wall 7.05 s) | >=900 -> FAIL |
| 2K prefill source reads / prefill accesses | 11,518 (exp153 profile) | 13170 / 6585 | 1 read/expert -> FAIL |
| 8K / 64K prefill tok/s | 299.1 / not run | not run | FAIL |
| Prefill parity 64/64, 32K/64K NIAH | not run | not run | FAIL |

No C++ prefill ring/chunk 4K–8K implementation was added; prefill remains Python layer loop + Python ring copy.

## Step 4 — server, audit, pytest, protected

| Check | Result |
|---|---|
| Live `welq serve --offload hybrid` NemoChonk | health=True nonstream=True SSE=True chunks=18 TTFT=0.0022s |
| HIP resource audit | 37 funcs; zero spills/priv=True |
| pytest | 139 passed, 0 failed, 0 skipped (35.7s) |
| Protected | 19 tags unchanged=True |
| Source/disk | forbidden=0, expandable=False, active streams=2, safe loader=True, free=387.72 GiB |

## Honest limitations

- The requested pure C++/HIP 40-layer runner, fused launch path, contiguous expert blob, AVX2 pool, zero-sync all-hit path and C++ prefill ring were NOT implemented. No speed gate passes (27.2/27.0 tok/s decode vs 75; 290.5 tok/s prefill vs 900).
- Cache tuning alone improves cache to 9.094 GiB and hit to 90.2–93.8% with peak 15.06 GiB, but budgets 13.8–15.0 GiB OOM’d in the Python working set; 8K/64K decode/prefill/NIAH and 32K/64K measurements were not run.
- Exact-FP32 64-token decode parity was run; prefill parity and NIAH were not run. No new HIP kernel was added; audit covers existing fetch_blobs + nemochonk_decode kernels.

## Reproduce

```bash
source exp_opt/exp_opt1/configs/baseline.env
P=exp_opt/exp_opt1/.venv/bin/python; S=exp_opt/exp_opt154/scripts
$P $S/step0_profile154.py
$P $S/step1_cache154.py
$P $S/step1_parity154.py
$P $S/step4_server154.py
$P $S/step4_kernel_audit154.py
$P $S/step4_protected_md5_154.py
$P $S/step4_source_audit154.py
$P $S/step4_pytest154.py
$P $S/make_tables154.py
```

exp154 README generated from `results/*.jsonl` by `make_tables154.py`; asserted cells match results and honest gate failures are recorded.
