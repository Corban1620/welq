# exp147 — Phase 15A: DSpine2 INT8 b8, GPU-mirror tiered KV, prefill speedups

All tables below are generated programmatically from `results/*.jsonl` by `scripts/make_tables147.py`. Hardware: RX 9070 XT / gfx1201, 16 GB VRAM; Qwen4-35B-A3B v127 and NemoChonk-Nano-95B-A7B exp146 anchor.

## Step 0 — Protected anchors and platforms

- NemoChonk exp146 protected anchor: 40 layers, text bytes 28,142,828,818 <= 28,162,207,394 (slack 19,378,576 B), bit_error0=True, repack=True, zero_pickle=True; Mean KL 0.66191, median 0.05011, Top-1 78.544%, WT2 PPL 6.5466; exp146 2K prefill 301.5 tok/s.
- DSpine2 INT8 artifact: 685,283,424 B = **0.63822 GiB** (limit 0.65 GiB, within=True); 120 quantized / 124 exact tensors, quant params 549,388,288, exact params 59,295,230, rel_l2 0.005996, max row rel 0.023137, sha256 `9d906bdaa46255cd…`.

## Step 1 — DSpine2-b8 per-channel/group-128 INT8 artifact, parity and lossless gates

| artifact | file bytes | GiB | bpw | quant tensors | exact tensors | rel L2 |
| --- | --- | --- | --- | --- | --- | --- |
| exp145 packed 4.0 bpw Col256 (before) | 411,594,864 | 0.38347 | 4.0 | - | - | - |
| exp147 INT8 group128 (attempt 1) | 669,086,328 | 0.62313 | - | 122 | 122 | 0.010438 |
| exp147 INT8 group128 (attempt 2) | 685,283,424 | 0.63822 | - | 120 | 124 | 0.005996 |

- exp145 before: BF16-source quantization delta min cos 0.791450, exact 0/16 rows; implementation parity min cos 0.999995, exact 16/16.

| parity check | steps | min cos | mean cos | exact 7-tok rows | token match | status |
| --- | --- | --- | --- | --- | --- | --- |
| INT8 vs pristine BF16 reference (16 real-context steps) | 16 | 0.998545 | 0.999705 | 15/16 | 111/112 | PASS |
| INT8 synthetic random-state diagnostic (not gate) | 16 | 0.997898 | 0.998715 | 6/16 | - | FAIL |

| mode | DSpark thresh | match | mean tau | draft ms | verify ms | status |
| --- | --- | --- | --- | --- | --- | --- |
| exp147 INT8 dspine2_fixed_m8 | None | 384/384 | 4.0412 | 17.325 | 22.243 | PASS |
| exp147 INT8 dspine2_adaptive | 0.3 | 384/384 | 3.9596 | 12.176 | 18.546 | PASS |
| exp145 4bpw dspine2_fixed_m8 | - | 384/384 | 4.0833 | 25.863 | - | PASS |
| exp145 4bpw dspine2_adaptive | - | 384/384 | 3.8812 | 10.326 | - | PASS |

- Sampled MC (T=1.0, top_p=0.95, N=2000, prompt 21 tok, support p=8, q=4): TV=0.011390 (<=0.03), top-5 max err=0.006099 (<=0.015), fallbacks=0, accept=0.9525 -> PASS.
- exp145 before MC TV=0.006625, fallbacks=0.

## Step 2 — Real GPU sink+recent tiered KV mirror parity at ctx=32768

| variant (frac:indexer) | ctx | ntok | prefill tok/s | max|d| vs ref | K0 match | DSpine2 match | DSpine verify ms | mirror GPU/host GiB | DDR5 miss | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.0:fp32 | 32768 | 64 | 2065.3 | 0 | 64/64 | 64/64 | 24.16 | 0.0000/0.0000 | 0.00% | PASS |
| 0.5:fp32 | 32768 | 64 | 2021.8 | 0 | 64/64 | 64/64 | 24.78 | 0.0896/0.0869 | 37.87% | PASS |
| 0.25:fp32 | 32768 | 64 | 2020.1 | 0 | 64/64 | 64/64 | 25.14 | 0.0455/0.1310 | 51.46% | PASS |

## Step 3 — Prefill speedups, 32-token parity and server SSE

| ctx | Qwen before tok/s | Qwen after tok/s | speedup | chunk | seg | after peak alloc/res GiB | before source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2048 | 2341.9 | 2290.3 | 0.978x | 8192 | 2048 | 12.948/13.102 | exp137/step2_b4prefill137 |
| 8192 | 2722.0 | 2719.0 | 0.999x | 8192 | 8192 | 13.127/13.285 | exp137/step2_b4prefill137 |
| 32768 | 2065.5 | 2663.1 | 1.289x | 8192 | 8192 | 13.629/13.775 | exp145/step3_tiered_parity145 |

| Qwen parity ctx | gen tokens | token match | logit cos | logit max abs | status |
| --- | --- | --- | --- | --- | --- |
| 8192 | 32 | 32/32 | 1.000000 | 0 | PASS |
| 32768 | 32 | 32/32 | 1.000000 | 0 | PASS |

| Nemo ctx | no-ring tok/s | ring tok/s | speedup | gen match | logit cos | logit max abs | ring peak GiB | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2048 | 241.59 | 245.83 | 1.018x | 32/32 | 1.0000012 | 0 | 14.844 | PASS |
| 8192 | 324.22 | 274.58 | 0.847x | 32/32 | 0.9999986 | 0 | 14.846 | PASS |

- Live server SSE (`welq serve --spec-mode dspine2 --engram-offload ram`): ready=True, load 18.52s, warmed TTFT **148.863 ms**, stream 78.25 tok/s, HTTP=200, pass=PASS.

## Step 4 — v127 multi-domain benchmark (20 prompts x 128 tokens, T=1.0 top_p=0.95)

| mode | category | n | mean tau | req tok/s | emit tok/s | draft ms | verify ms | mean peak GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| k0 | Code-Edit/Diff | 4 | 1.000 | 116.8 | 116.8 | 0.00 | 0.00 | 13.248 |
| k0 | Code Gen | 4 | 1.000 | 117.4 | 117.4 | 0.00 | 0.00 | 13.252 |
| k0 | Tools/JSON | 4 | 1.000 | 116.7 | 116.7 | 0.00 | 0.00 | 13.330 |
| k0 | Math/Reasoning | 4 | 1.000 | 117.5 | 117.5 | 0.00 | 0.00 | 13.334 |
| k0 | General Chat | 4 | 1.000 | 117.0 | 117.0 | 0.00 | 0.00 | 13.348 |
| k0 | Overall | 20 | 1.000 | 117.1 | 117.1 | 0.00 | 0.00 | 13.302 |
| mtp | Code-Edit/Diff | 4 | 4.857 | 200.5 | 200.5 | 4.14 | 18.90 | 13.857 |
| mtp | Code Gen | 4 | 2.621 | 166.8 | 166.8 | 2.01 | 13.25 | 13.596 |
| mtp | Tools/JSON | 4 | 2.641 | 168.0 | 168.0 | 2.06 | 13.35 | 13.900 |
| mtp | Math/Reasoning | 4 | 3.716 | 198.4 | 198.4 | 3.15 | 15.19 | 13.689 |
| mtp | General Chat | 4 | 2.321 | 152.2 | 152.2 | 2.02 | 13.01 | 13.750 |
| mtp | Overall | 20 | 3.231 | 177.2 | 177.2 | 2.68 | 14.74 | 13.758 |
| dflash2 | Code-Edit/Diff | 4 | 5.211 | 189.9 | 189.9 | 2.86 | 23.88 | 14.204 |
| dflash2 | Code Gen | 4 | 3.810 | 148.3 | 148.3 | 2.81 | 22.08 | 13.971 |
| dflash2 | Tools/JSON | 4 | 3.219 | 125.6 | 125.6 | 2.83 | 21.98 | 14.274 |
| dflash2 | Math/Reasoning | 4 | 4.534 | 180.6 | 180.6 | 2.79 | 21.84 | 14.053 |
| dflash2 | General Chat | 4 | 2.663 | 105.7 | 105.7 | 2.82 | 21.75 | 14.102 |
| dflash2 | Overall | 20 | 3.888 | 150.0 | 150.0 | 2.82 | 22.31 | 14.121 |
| dspine2_fixed | Code-Edit/Diff | 4 | 4.219 | 115.5 | 115.5 | 11.35 | 23.92 | 14.330 |
| dspine2_fixed | Code Gen | 4 | 3.623 | 101.4 | 101.4 | 11.30 | 23.03 | 14.299 |
| dspine2_fixed | Tools/JSON | 4 | 4.702 | 132.0 | 132.0 | 11.36 | 23.32 | 14.299 |
| dspine2_fixed | Math/Reasoning | 4 | 4.495 | 126.3 | 126.3 | 11.37 | 23.39 | 14.299 |
| dspine2_fixed | General Chat | 4 | 2.886 | 81.6 | 81.6 | 11.32 | 23.21 | 14.299 |
| dspine2_fixed | Overall | 20 | 3.985 | 111.3 | 111.3 | 11.34 | 23.37 | 14.305 |

- exp147 INT8 **multi-domain** fixed draft 11.34 ms / 111.3 tok/s (exp145 4bpw multi-domain draft 9.97 ms / 114.3 tok/s -> slower); **lossless** fixed draft 25.86 ms vs exp145 25.86 ms, adaptive 10.33 ms vs exp145 10.33 ms.

## Step 5 — Ultra-long tiered KV with real GPU sink+recent mirror (v127)

| ctx | frac | idx | mode | prefill tok/s | tok/s | tau | draft ms | verify ms | peak alloc/res GiB | DDR5 miss | mirror GPU/host GiB | RSS GiB | NIAH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 262144 | 1.0 | fp8 | dflash2 | 1617.0 | 31.8 | 1.846 | 3.57 | 53.97 | 14.679/14.994 | 0.00% | 0.000/0.000 | 14.57 | PASS |
| 262144 | 1.0 | fp8 | dspine2 | 1636.5 | 42.5 | 2.667 | 15.47 | 46.95 | 14.682/15.051 | 0.00% | 0.000/0.000 | 15.91 | PASS |
| 262144 | 1.0 | fp8 | k0 | 1661.1 | 50.4 | 1.000 | 0.00 | 0.00 | 14.547/15.020 | 0.00% | 0.000/0.000 | 14.03 | PASS |
| 524288 | 0.35 | fp8 | dflash2 | 1418.8 | 31.6 | 2.546 | 3.65 | 64.88 | 14.539/14.961 | 70.51% | 0.986/1.827 | 17.44 | PASS |
| 524288 | 0.35 | fp8 | dspine2 | 1439.8 | 32.6 | 2.454 | 12.53 | 54.13 | 14.468/14.898 | 65.35% | 0.986/1.827 | 17.83 | PASS |
| 524288 | 0.5 | fp8 | k0 | 1462.4 | 27.2 | 1.000 | 0.00 | 0.00 | 14.522/15.092 | 43.34% | 1.408/1.405 | 15.53 | PASS |
| 1048576 | 0.14 | fp8 | dflash2 | 1084.0 | 28.4 | 2.667 | 3.73 | 89.61 | 14.713/15.002 | 80.43% | 0.789/4.837 | 20.35 | PASS |
| 1048576 | 0.14 | fp8 | dspine2 | 1092.5 | 52.8 | 6.000 | 12.85 | 77.36 | 14.700/15.105 | 77.12% | 0.789/4.837 | 20.88 | PASS |
| 1048576 | 0.21 | fp8 | k0 | 1105.3 | 22.4 | 1.000 | 0.00 | 0.00 | 14.646/15.117 | 75.56% | 1.183/4.443 | 18.61 | PASS |

## Step 5 — Kernel/source/protected/pytest audits and cleanup

| HIP source | compile rc | functions | 0 private/spills | sha256 |
| --- | --- | --- | --- | --- |
| dspine2_int8.hip | 0 | 17 | PASS | fd0eae379b68404d… |
| qwen4_decode.hip | 0 | 410 | PASS | 8d20c26c551d67ed… |
| tiered_kv.hip | 0 | 7 | PASS | 500c5b489989ef67… |
- Kernel resource audit: 434 compiled functions across 3 touched sources, all 0 private / 0 VGPR spills / 0 SGPR spills -> PASS.
- Source audit: 100 Python files compiled/imported; forbidden imports=0, sys.path patches=0, xseg files=0, persistent streams=2 ([['welq/engine/qwen4_engine.py', 1], ['welq/engine/nemochonk_engine.py', 1]]) -> PASS.
- pytest: exp147 `4 passed, 1 skipped in 1.24s `; full `90 passed, 18 skipped in 5.51s ` -> PASS.
- Protected assets: 13 tags unchanged=True, exp141 sha256sum ok=True -> PASS.
- Cleanup/disk: downloaded DSpine2 BF16/cache removed=True; clean INT8 artifact kept (`work/dspine2_welq_int8`, 0.638 GiB if available); current free disk **334.10 GiB** (>=48 target) -> PASS.

## Gate verdict (honest)

| Gate | Result |
| --- | --- |
| DSpine2 INT8 artifact <=0.65 GiB, zero-pickle | PASS |
| BF16-source 16 real steps min cos >=0.998 | PASS |
| BF16-source >=15/16 exact argmax rows | PASS |
| Greedy 384/384 fixed + adaptive | PASS |
| MC N=2000 T=1.0 TV <=0.03, 0 fallbacks | PASS |
| 32K GPU-mirror KV max|d| == 0.0 | PASS |
| 32K GPU-mirror KV 64/64 K0 + DSpine2 | PASS |
| Ultra-long 256K/512K/1M NIAH 9/9 | PASS |
| Ultra-long VRAM <=15.6 GiB | PASS |
| 512K/1M sparse DDR5 miss <60% | MISS |
| Qwen prefill 8K >=3600 tok/s | MISS |
| Qwen prefill 32K >=3000 tok/s | MISS |
| Nemo offloaded prefill 2K >=650 tok/s | MISS |
| Nemo offloaded prefill 8K >=650 tok/s | MISS |
| Qwen prefill parity 32/32 @8K+32K | PASS |
| Nemo ring parity 32/32 @2K+8K | PASS |
| DSpine2 INT8 draft <=2.2 ms/block | MISS |
| Server SSE TTFT <=180 ms | PASS |
| Touched HIP kernels 0 private/spills | PASS |
| Source purity, no exp_opt imports/sys.path, <=2 streams | PASS |
| pytest 100% pass | PASS |
| Protected assets 13/13 unchanged | PASS |
| Downloaded BF16 cleaned + free disk >=48 GiB | PASS |

**Honest gate summary: MISS** on 6 gate(s): 512K/1M sparse DDR5 miss <60%; Qwen prefill 8K >=3600 tok/s; Qwen prefill 32K >=3000 tok/s; Nemo offloaded prefill 2K >=650 tok/s; Nemo offloaded prefill 8K >=650 tok/s; DSpine2 INT8 draft <=2.2 ms/block.

Honest notes: DSpine2 INT8 improves artifact accuracy (BF16-source real-step cos .998545 min / 15/16 exact rows vs exp145 BF16-source .791449 min / 0/16) within 0.638 GiB but the WMMA INT8 draft is slower than the packed 4.0 bpw draft, so draft-speed/overall targets remain unmet. Qwen large-chunk prefill improves 32K from 2065.5 to ~2663 tok/s but falls short of 3000/3600; Nemo ring overlap gives only a small 2K gain and regresses at 8K; the packed offload prefill is H2D/compute bound, not a ring-slot limit. Ultra-long rows use the real sink+recent GPU mirror; a 256K-token ring gives 43% sparse DDR5 misses at 512K/0.5 (k0 PASS <60%), but the 16 GB VRAM ceiling forces smaller 1M ring fractions (0.21 k0 / 0.14 drafts) where sparse misses remain 75.6% (k0) and >60%, so the 1M + draft 512K miss gates fail honestly while all 9/9 NIAH answers and <=15.6 GiB peaks PASS.

