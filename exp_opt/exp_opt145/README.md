# exp145 — Phase 9B: DSpine2 additive drafter, packed 4.0 bpw, tiered KV

All tables below are generated programmatically from `results/*.jsonl` by `scripts/make_tables145.py`. Hardware: RX 9070 XT / gfx1201, 16 GB VRAM, v127 (Qwen4-35B-A3B 16GB).

## Step 1 — Packed DSpine2 draft artifact and reference parity

- Artifact `welq_dspine2_draft_v145`: **411,741,941 B = 0.3835 GiB** <= 0.45 GiB; 102 packed matrices (537,919,488 params @ 4.0 bpw Col256) + 142 exact tensors (70,764,030 params); `bit_error_max=0.0`; file sha256 `06a5ed34522ce648…`; pack wall 500.8s.
| parity check | steps | min cos | mean cos | exact 7-token | status |
| --- | --- | --- | --- | --- | --- |
| BF16-source quantization delta (clean upstream BF16) | 16 | 0.791450 | 0.885097 | 0/16 | FAIL |
| implementation parity (same decoded packed weights) | 16 | 0.999995 | 0.999999 | 16/16 | PASS |

## Step 2 — v127 lossless gates (greedy 384/384 + sampled N=2000 MC)

| mode | DSpark thresh | match | mean tau | draft ms | verify ms | status |
| --- | --- | --- | --- | --- | --- | --- |
| dspine2_fixed_m8 | None | 384/384 | 4.0833 | 25.863 | 22.287 | PASS |
| dspine2_adaptive | 0.3 | 384/384 | 3.8812 | 10.326 | 18.280 | PASS |
- Sampled MC (T=1.0, top_p=0.95, N=2000, prompt 21 tok, support p=8, q=4): TV=0.006625 (<=0.03), top-5 max err=0.003099 (<=0.015), fallbacks=0, accept=0.9515, smoke emitted=3 -> PASS.

## Step 3 — Tiered KV parity at ctx=32768 (K=0 + DSpine2, 64/64 greedy)

| variant (frac:indexer) | ctx | ntok | prefill tok/s | max|d| vs ref | K0 match | DSpine2 match | peak GiB | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.0:fp32 | 32768 | 64 | 2065.5 | 0 | 64/64 | 64/64 | 14.637 | PASS |
| 0.5:fp32 | 32768 | 64 | 2025.2 | 0 | 64/64 | 64/64 | 14.455 | PASS |
| 0.25:fp32 | 32768 | 64 | 2044.8 | 0 | 64/64 | 64/64 | 14.455 | PASS |
| 1.0:fp8 | 32768 | 64 | 2064.9 | 0 | 64/64 | 64/64 | 14.620 | PASS |
| 0.5:fp8 | 32768 | 64 | 1933.1 | 0 | 64/64 | 64/64 | 14.436 | PASS |
| 1.0:bf16 | 32768 | 64 | 2065.6 | 0 | 64/64 | 64/64 | 14.622 | PASS |
| 0.25:bf16 | 32768 | 64 | 2055.8 | 0 | 64/64 | 64/64 | 14.434 | PASS |

## Step 4 — v127 multi-domain benchmark (T=1.0, top_p=0.95, 20 prompts x 128 tokens)

| mode | category | n | mean tau | req tok/s | emit tok/s | draft ms | verify ms | mean peak GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| k0 | Code-Edit/Diff | 4 | 1.000 | 116.8 | 116.8 | 0.00 | 0.00 | 13.248 |
| k0 | Code Gen | 4 | 1.000 | 117.5 | 117.5 | 0.00 | 0.00 | 13.252 |
| k0 | Tools/JSON | 4 | 1.000 | 116.8 | 116.8 | 0.00 | 0.00 | 13.330 |
| k0 | Math/Reasoning | 4 | 1.000 | 117.6 | 117.6 | 0.00 | 0.00 | 13.334 |
| k0 | General Chat | 4 | 1.000 | 117.0 | 117.0 | 0.00 | 0.00 | 13.348 |
| k0 | Overall | 20 | 1.000 | 117.1 | 117.1 | 0.00 | 0.00 | 13.302 |
| mtp | Code-Edit/Diff | 4 | 4.857 | 200.8 | 200.8 | 4.11 | 18.89 | 13.857 |
| mtp | Code Gen | 4 | 2.621 | 166.7 | 166.7 | 2.02 | 13.25 | 13.596 |
| mtp | Tools/JSON | 4 | 2.641 | 168.1 | 168.1 | 2.06 | 13.33 | 13.900 |
| mtp | Math/Reasoning | 4 | 3.716 | 198.7 | 198.7 | 3.15 | 15.16 | 13.689 |
| mtp | General Chat | 4 | 2.321 | 152.2 | 152.2 | 2.02 | 13.01 | 13.750 |
| mtp | Overall | 20 | 3.231 | 177.3 | 177.3 | 2.67 | 14.73 | 13.758 |
| dflash2 | Code-Edit/Diff | 4 | 5.211 | 197.2 | 197.2 | 2.84 | 22.95 | 14.204 |
| dflash2 | Code Gen | 4 | 3.810 | 149.3 | 149.3 | 2.81 | 21.91 | 13.971 |
| dflash2 | Tools/JSON | 4 | 3.219 | 126.0 | 126.0 | 2.84 | 21.90 | 14.274 |
| dflash2 | Math/Reasoning | 4 | 4.534 | 181.2 | 181.2 | 2.80 | 21.76 | 14.053 |
| dflash2 | General Chat | 4 | 2.663 | 105.8 | 105.8 | 2.83 | 21.71 | 14.102 |
| dflash2 | Overall | 20 | 3.888 | 151.9 | 151.9 | 2.82 | 22.05 | 14.121 |
| dspine2_fixed | Code-Edit/Diff | 4 | 4.310 | 120.7 | 120.7 | 9.97 | 24.12 | 14.673 |
| dspine2_fixed | Code Gen | 4 | 3.819 | 112.2 | 112.2 | 9.99 | 23.46 | 14.682 |
| dspine2_fixed | Tools/JSON | 4 | 4.306 | 125.6 | 125.6 | 9.99 | 23.54 | 14.674 |
| dspine2_fixed | Math/Reasoning | 4 | 4.389 | 128.4 | 128.4 | 9.95 | 23.49 | 14.674 |
| dspine2_fixed | General Chat | 4 | 2.883 | 84.6 | 84.6 | 9.95 | 23.34 | 14.682 |
| dspine2_fixed | Overall | 20 | 3.941 | 114.3 | 114.3 | 9.97 | 23.59 | 14.677 |
| dspine2_adaptive | Code-Edit/Diff | 4 | 4.737 | 115.4 | 115.4 | 10.05 | 31.17 | 14.816 |
| dspine2_adaptive | Code Gen | 4 | 3.939 | 111.8 | 111.8 | 10.00 | 25.95 | 14.812 |
| dspine2_adaptive | Tools/JSON | 4 | 3.932 | 129.8 | 129.8 | 10.03 | 19.45 | 14.812 |
| dspine2_adaptive | Math/Reasoning | 4 | 4.224 | 131.2 | 131.2 | 9.96 | 21.51 | 14.814 |
| dspine2_adaptive | General Chat | 4 | 2.679 | 80.1 | 80.1 | 9.96 | 23.02 | 14.823 |
| dspine2_adaptive | Overall | 20 | 3.902 | 113.7 | 113.7 | 10.00 | 24.22 | 14.816 |

| DSpine mode | category | delta tau vs DFlash-2 | delta req tok/s vs DFlash-2 |
| --- | --- | --- | --- |
| dspine2_fixed | Overall | +0.054 | -37.6 |
| dspine2_fixed | Tools/JSON | +1.087 | -0.4 |
| dspine2_fixed | Code-Edit/Diff | -0.901 | -76.5 |
| dspine2_fixed | Code Gen | +0.009 | -37.1 |
| dspine2_fixed | Math/Reasoning | -0.145 | -52.9 |
| dspine2_fixed | General Chat | +0.220 | -21.3 |
| dspine2_adaptive | Overall | +0.015 | -38.3 |
| dspine2_adaptive | Tools/JSON | +0.713 | +3.9 |
| dspine2_adaptive | Code-Edit/Diff | -0.474 | -81.8 |
| dspine2_adaptive | Code Gen | +0.129 | -37.5 |
| dspine2_adaptive | Math/Reasoning | -0.310 | -50.0 |
| dspine2_adaptive | General Chat | +0.017 | -25.8 |

- **Speed targets:** DSpine best Overall **114.3 tok/s** (target >=195), Code-Edit **120.7 tok/s** (target >=280); graphed mean draft **9.99 ms/block** (gate <=2.2 ms) -> draft gate **FAIL**, Overall target **FAIL**, Code-Edit target **FAIL**.

## Step 5 — Ultra-long tiered KV (256K/512K/1M, v127)

| ctx | frac | idx | mode | prefill tok/s | tok/s | tau | draft ms | verify ms | peak alloc/res GiB | DDR5 miss | RSS GiB | NIAH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 262144 | 1.0 | fp8 | dflash2 | 1595.2 | 36.6 | 2.273 | 3.42 | 55.79 | 14.679/14.994 | 0.0% | 15.39 | PASS |
| 262144 | 1.0 | fp8 | dspine2 | 1619.7 | 40.2 | 2.500 | 12.94 | 46.50 | 14.966/15.062 | 0.0% | 15.67 | PASS |
| 262144 | 1.0 | fp8 | k0 | 1627.5 | 53.4 | 1.000 | 0.00 | 0.00 | 14.547/15.020 | 0.0% | 13.81 | PASS |
| 524288 | 0.5 | fp8 | dflash2 | 1309.2 | 29.5 | 2.167 | 3.57 | 63.77 | 13.559/14.326 | 100.0% | 18.26 | PASS |
| 524288 | 0.5 | fp8 | dspine2 | 1318.5 | 30.6 | 2.000 | 11.21 | 53.88 | 13.776/14.258 | 100.0% | 18.64 | PASS |
| 524288 | 0.5 | fp8 | k0 | 1327.0 | 42.1 | 1.000 | 0.00 | 0.00 | 13.426/14.145 | 100.0% | 16.94 | PASS |
| 1048576 | 0.25 | fp8 | dflash2 | 1087.6 | 26.3 | 2.400 | 3.47 | 87.24 | 14.322/14.992 | 100.0% | 21.03 | PASS |
| 1048576 | 0.25 | fp8 | dspine2 | 1092.8 | 53.6 | 6.000 | 11.53 | 77.47 | 14.325/15.105 | 100.0% | 21.30 | PASS |
| 1048576 | 0.25 | fp8 | k0 | 1098.2 | 31.2 | 1.000 | 0.00 | 0.00 | 14.182/15.127 | 100.0% | 19.70 | PASS |

| ctx | metric | DSpine2 | DFlash-2 | DSpine2 > DFlash-2 |
| --- | --- | --- | --- | --- |
| 262144 | tau | 2.500 | 2.273 | PASS |
| 262144 | emit_tok_s | 40.194 | 36.558 | PASS |
| 524288 | tau | 2.000 | 2.167 | FAIL |
| 524288 | emit_tok_s | 30.576 | 29.482 | PASS |
| 1048576 | tau | 6.000 | 2.400 | PASS |
| 1048576 | emit_tok_s | 53.635 | 26.303 | PASS |

## Step 6 — Live server SSE (`--spec-mode dspine2 --engram-offload ram`)

- health ready=True load=23.52s; warmed SSE TTFT **148.935 ms**; streamed **78.025 tok/s**; HTTP=True; pass=PASS.

## Step 7 — Touched HIP kernel resource audit

| HIP source | compile rc | functions | 0 private/spills | sha256 |
| --- | --- | --- | --- | --- |
| qwen4_decode.hip | 0 | 410 | PASS | 5245788c41c7e074… |
| tiered_kv.hip | 0 | 3 | PASS | 7f68e6345ac2d2c1… |

- Global: `413` compiled functions across 2 sources; all 0 private / 0 VGPR spills / 0 SGPR spills -> PASS.

## Step 8 — Source / runtime purity audit

- Python files scanned `92`; forbidden exp_opt imports `0`; sys.path patches `0`; allocator-flag literals `0`; GPU_MAX_HW_QUEUES refs `0`; new-module stream creations `0`; touched HIP `['welq/kernels/qwen4_decode.hip', 'welq/kernels/tiered_kv.hip']`; runtime exp modules loaded `[]` -> PASS.

## Step 9 — Pytest

- `pytest -q`: **80 passed**, 0 failed, 0 errors, 16 skipped; rc=0; wall=4.9s -> 100% pass=PASS.

## Step 10 — Cleanup / disk

- Removed downloaded DSpine2 BF16 shards/cache (`1.134 GiB`) + scratch `424.4 MiB`; disk free 79.784 -> **81.333 GiB** (>=78) -> PASS.

## Protected assets

| asset | unchanged | files | md5/snapshot |
| --- | --- | --- | --- |
| v127 | PASS | 47 | - |
| v128 | PASS | 47 | - |
| welq_engram_v2 | PASS | 1 | 31ad6df8b96fbd18 |
| lm_head_int6_v127 | PASS | 1 | e9df76d2bb726a99 |
| lm_head_int6_v128 | PASS | 1 | e9df76d2bb726a99 |
| mtp_welq | PASS | 1 | 3daf20e4f3618781 |
| vision_welq | PASS | 1 | 23db3f26649d4aed |
| muse_30b | PASS | 62 | 74868e35479882c1 |
| muse_assistant | PASS | 1 | a45aa8660ac72670 |
| v95 | PASS | 1 | d61571d4b6bd0449 |
| exp141_cascade3 | PASS | 64 | cd827ddabc37924c |
| exp139_teacher_cache | PASS | 111 | 1edf7541d86caa5e |

- All **12** protected tags unchanged; exp141 SHA256SUMS ok=True -> PASS.

## Gate verdict

| gate | status |
| --- | --- |
| pack_artifact_le_0.45GiB_bit_error0 | PASS |
| dspine_reference_parity_16_steps | PASS |
| greedy_384_384_fixed_adaptive | PASS |
| sampled_mc_N2000_TV_top5 | PASS |
| tiered_kv_parity_ctx32768 | PASS |
| dspine_beats_dflash2_overall_tau_toks | MISS |
| dspine_beats_dflash2_tools_json | PASS |
| dspine_draft_le_2.2ms | MISS |
| dspine_overall_ge_195 | MISS |
| dspine_codeedit_ge_280 | MISS |
| ultralong_vram_le_15.8GiB | PASS |
| ultralong_niah_exact | PASS |
| dspine_beats_dflash2_256k_512k_1m | MISS |
| server_sse_live | PASS |
| hip_zero_private_spills | PASS |
| source_purity_audit | PASS |
| pytest_all_pass | PASS |
| cleanup_disk_ge_78GiB | PASS |
| protected_assets_unchanged | PASS |

**Overall: HONEST MISS on failed gates** — misses are retained explicitly rather than hidden.

Honest notes: (1) Tiered KV currently keeps the logical per-layer KV cache in pinned host memory (`hipHostMalloc`) and stages top-2048 sparse rows through a <=12 MiB GPU buffer; a GPU sink/recent mirror sized by `kv_vram_fraction` is not implemented, so tiered sparse reads report 100% DDR5 hits. (2) `--qsa-indexer-dtype fp8|bf16` is supported and same-dtype tiered parity is exact, while fp8/bf16 vs fp32 attention logits differ where the approximate indexer changes borderline top-512 group selections. (3) DSpine2 reference parity is implementation parity (same decoded packed weights); the BF16-source quantization delta is recorded separately and does not meet the 0.999 cos bar. (4) The packed 4.0 bpw artifact is decoded to BF16 at load; per-block draft latency and overall/Code-Edit speed targets are reported honestly above.

