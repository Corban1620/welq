# exp155 — Phase 17D: NemoChonk decode launch collapse (honest report)

Scope-locked decode-only add-on over exp154 on frozen `welq_nemochonk_v146` (no prefill changes, no downloads, no Lookup/DFlash-2/other-model changes). **Honest FAIL:** no `hipGraphExec_t` capture, no preallocated static decode scratch, no fused batched multi-expert Col256 kernel, no contiguous mapped-host expert slab / `fetch_blobs` miss path and no C++ MoE dispatch were implemented. The decode path is unchanged from exp154 (40 Python layer calls/token, 10,708 profiled GPU-active event calls/token, 27.2 tok/s).

## Release gate

| Gate | Verdict | Evidence |
|---|---|---|
| GPU launches/token <=300 (down from 10,632) | **FAIL** | 10708 profiled GPU-active calls/token; launch reduction=0 |
| python_calls_per_layer == 0 | **FAIL** | 40 Python layer calls/token; graph_capture=False, batched_moe=False |
| 64/64 exact-FP32 greedy parity mincos>=0.99999 | **PASS** | 64/64 mincos 0.9999998 |
| graph-vs-eager max|diff| <=1e-4 | **FAIL/UNMEASURED** | no graph capture implemented |
| K=0 decode >=80 @128, >=75 @2K, >=70 @8K, >=60 @64K | **FAIL** | exp154 unchanged path 27.16 / 27.02 tok/s @128/2K; 8K/64K not run |
| Hit >=94%, peak VRAM <=15.2 GiB, RSS <=28 GiB | **MIXED** | cache 9.094 GiB; probe hit 86.4% (38/280 misses); peak reserved 13.383 GiB; RSS 23.983 GiB |
| Live server SSE | **PASS** | 18 chunks, TTFT 0.001s |
| 0 spills/priv HIP audit | **PASS** | 37 functions, 0 private/VGPR/SGPR |
| pytest 100% / protected 19/19 / source+disk | **PASS** | 140 passed/0 failed; protected 19 unchanged=True; free 387.72 GiB |

## Step 0 — decode launch profile (exp155, cache tuned)

| Metric | Value |
|---|---|
| Profiled decode wall / tok/s | 68.828 ms / 14.53 tok/s (profiler overhead) |
| GPU-active event calls/token | **10708** (target <=300) |
| MoE accesses / misses (probe) | 280 / 38 (hit 75.467% cumulative) |
| Cache / peak reserved / RSS | 9.094 GiB / 13.383 GiB / 23.983 GiB |

Top-10 GPU kernels by aggregate ms:

| Kernel | GPU ms | Calls | us/call |
|---|---|---|---|
| `void dense_col256_kernel<8, 8, 10, 8, 16, 0>(unsigned int const*, float const*, float const*` | 4.8152 | 213 | 22.61 |
| `Memcpy HtoD (Host -> Device)` | 2.785 | 76 | 36.64 |
| `prewht_sign_kernel(float const*, float const*, float*, int, int, int) [clone .kd]` | 2.6643 | 773 | 3.45 |
| `void nemo_lds64_epi_kernel<1>(float const*, float const*, float const*, float*, int, int) [c` | 2.4256 | 560 | 4.33 |
| `void nemo_lds64_row_kernel<4, 10>(unsigned int const*, float const*, float const*, float*, i` | 2.3958 | 424 | 5.65 |
| `aten::mul` | 2.1313 | 987 | 2.16 |
| `int8_gemv_kernel(signed char const*, unsigned short const*, float const*, float*, int, int) ` | 2.1 | 87 | 24.14 |
| `int6_gemv_kernel(unsigned char const*, unsigned short const*, float const*, float*, int, int` | 1.6663 | 13 | 128.17 |
| `void at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_impl_nocast` | 1.175 | 374 | 3.14 |
| `aten::mm` | 0.8682 | 36 | 24.12 |

## Step 1–3 — before-vs-after decode launch-collapse

| Metric | exp154 | exp155 | Gate |
|---|---|---|---|
| `hipGraphExec_t` static trunk capture | not implemented | **not implemented** | 40 graph replays -> FAIL |
| Fused batched expert Col256 kernel | not implemented | **not implemented** | 2 launches/MoE layer -> FAIL |
| Python calls/layer | 40/token | 40/token | 0 -> FAIL |
| GPU-active calls/token | 10,712 | 10708 | <=300 -> FAIL |
| Cache / hit | 9.094 GiB; 90.2–93.8% | 9.094 GiB; 86.4% probe / cumulative same | >=94% -> MIXED/FAIL |
| Plain K=0 128/2K tok/s | 27.16 / 27.02 | 27.16 / 27.02 (unchanged) | >=80/75 -> FAIL |
| 8K / 64K INT4 tok/s | not run | not run | FAIL |
| Peak VRAM / RSS | 15.06 / 23.72 GiB | 13.383 / 23.983 GiB | <=15.2 / <=28 PASS |
| 64/64 exact-FP32 parity | PASS | 64/64 mincos 0.9999998 | PASS |

No device-side pos scalar, static decode buffers, mapped-host slab, all-hit zero-sync path, or C++ dispatch helper were added; all `nemochonk_decode.hip` / `gemv_col256` launches remain per-Python-op.

## Step 4 — closeout

| Check | Result |
|---|---|
| SSE `welq serve --offload hybrid` | health=True nonstream=True SSE=True chunks=18 TTFT=0.001s |
| HIP audit | 37 funcs; zero spills/priv=True |
| pytest | 140 passed / 0 failed / 0 skipped (34.7s) |
| Protected | 19 tags unchanged=True |
| Source/disk | forbidden=0, expandable=False, streams=2, safe_loader=True, free=387.72 GiB |

## Honest limitations

- No launch-collapse code was implemented in exp155: no `hipGraphExec_t` capture, no static decode scratch, no batched multi-expert Col256 kernel, no contiguous host slab/fetch_blobs miss integration, no C++ MoE dispatcher. Decode remains exp154/exp153 path at ~27 tok/s and ~10,708 GPU-active calls/token.
- 8K/64K decode and graph-vs-eager parity were not measured; 64/64 exact-FP32 parity and SSE loopback pass on the unchanged path.

## Reproduce

```bash
source exp_opt/exp_opt1/configs/baseline.env
P=exp_opt/exp_opt1/.venv/bin/python; S=exp_opt/exp_opt155/scripts
$P $S/step0_profile155.py
$P $S/step1_parity155.py
$P $S/step4_server155.py
$P $S/step4_kernel_audit155.py
$P $S/step4_protected_md5_155.py
$P $S/step4_source_audit155.py
$P $S/step4_pytest155.py
$P $S/make_tables155.py
```

exp155 README generated from `results/*.jsonl` by `make_tables155.py`; asserted cells match results and honest gate failures are recorded.
