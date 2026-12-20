# exp138 — Phase 10A: Muse-Glimmer-1.5-30B WELQ 2.5bpw + DFlash-2 + native engine

First non-Qwen4 architecture through the modular `welq/models/` registry: 52-layer dense
Muse-Glimmer-1.5-30B quantized to strict Honkware 2.5bpw tensor byte ceilings with 32-step
`TB_circ` per-matrix sensitivity allocation, full 11-domain paired BF16-teacher quality
showdown vs Honkware EXL3 2.5bpw, native gfx1201 single-launch HIP decode/MR-verify engine,
and officially packed 4.0bpw DFlash-2 assistant (grouped dynamic conv, rank-256/top-16
selector, DSpark truncation, lossless greedy/sampled verification). All tables below are
generated from `exp_opt/exp_opt138/results/*.jsonl` by `scripts/make_tables138.py` with
exact cell-parity assertions. Protected Qwen4 assets (v127/v128 snapshots, `mtp_welq.pt`,
`vision_welq.pt`, v95) are unchanged.

## Summary
- **Model:** 52 layers, hidden 6656, inter 19968, 32Q/2KV, head_dim 128, vocab 202048, 39 SWA-2048 + 13 global NoPE; exact HF architecture parity (512 positions, max|logit| 0.0, cos 1.0).
- **Eval/cal:** frozen 11-domain suite 57 convs / 32281 assistant tokens; `cal_bal_muse` 262144 tokens zero-leakage (char64 disjoint); BF16 teacher cache 32281 tokens.
- **Step 1 assets/bytes:** BF16 59,581,842,047 B downloaded and deleted after teacher cache (reclaimed 55.49 GiB), teacher cache 32281 tokens / 12.149 GiB in /dev/shm; 52/52 layers, 416/416 matrices `bit_error==0.0`, repack 416/416, zero sidecars; ALL text tensor buckets <= Honkware ceilings.
- **Quality vs Honkware:** WELQ Mean KL **0.091895** vs **0.103197**, Median KL **0.003482** vs **0.004165**, Top-1 **92.720%** vs **92.568%**, PPL **2.3317** vs **2.2438**; domain KL wins 10/11, Top-1 wins 7/11 -> HONEST MISS: PPL miss (Mean KL/Median KL/Top-1 win).
- **Assistant:** 47 4.0bpw matrices + raw norms/base kernels/codebooks -> 1547521236 B (1.441 GiB) <= 1.85 GiB; bit_error 0, strict reload PASS.
- **Engine:** exact-FP32 parity 256/256 tokens, min cos 0.99999756, graph-vs-eager max|diff| 0.0; live K=0 ctx128 **25.85 tok/s**; probe ctx128/2048/8192 **25.92/23.01/21.19 tok/s**, ctx2K peak 8.631 GiB; 64K INT4 peak **11.885 GiB** (<=14.8).
- **DFlash:** greedy **256/256** fixed M=8 and **256/256** DSpark; MC N=2000 T=1.0 TV **0.000000** (top-5 0.000000), accept 1.0000 vs 1.0000; bench peak VRAM 10.772 GiB, max emit tok/s 18.42 -> effective gate HONEST MISS.
- **Gates:** server SSE PASS; HIP audit **840 functions 0 private/spills**; pytest **6 fast + 1 GPU pass** (+ allfast 39); source audit PASS, disk 67.74 GiB; protected v127/v128 unchanged.

## Step 0 — architecture, frozen eval suite and zero-leakage calibration

| model | layers | hidden | inter | attn | head_dim | vocab | attention pattern |
| --- | --- | --- | --- | --- | --- | --- | --- |
| architecture | 52 | 6656 | 19968 | 32Q/2KV | 128 | 202048 | 39 SWA-2048 / 13 full NoPE |
| norm/scale | rms_eps 1e-05 | post_eps 1e-08 | qk_scale 3.87 | out_mult 0.19611613513818404 | softcap 20.0 | silu | Apache-2.0 |

| asset | repo | files | bytes | GiB | note |
| --- | --- | --- | --- | --- | --- |
| BF16 HF snapshot | meta-models/Muse-Glimmer-1.5-30B | 24 | 59581842047 | 55.490 | PASS |
| Honkware EXL3 2.5bpw | Honkware/Muse-Glimmer-1.5-30B-exl3-2.5bpw | - | 13028998720 | 12.134 | ceilings locked |
| Assistant BF16 | meta-models/Muse-Glimmer-1.5-30B-assistant | - | - | - | packed 4.0bpw WELQ |

| check | result | threshold | status |
| --- | --- | --- | --- |
| HF architecture parity | 512 positions; max abs logit 0.0; cos 1.0; max abs layer 0.0; next-token 23942 match | exact bit-identical | PASS |
| frozen Muse eval suite | 57 convs / 11 domains / 32281 assistant tokens / 65701 total tokens | first 5/domain + 2 Short Chat | PASS |
| cal_bal_muse | 4 buckets x 32 x 2048 = 262144 tokens; zero_leakage True; cal/eval char64 sets 907931/166102 disjoint; skipped 18 | zero leakage | PASS |

## Step 1 — assets, exact Honkware ceilings, sensitivity allocation and packed build

| cache | convs | tokens | dtype | raw bytes | raw GiB | wall s | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 teacher logprobs | 57 | 32281 | float16 | 13044622976 | 12.149 | 77.2 | PASS |

### Per-matrix rate allocation (32-step TB_circ, <= Honkware text matrix ceiling)

| rate | matrices | bytes |
| --- | --- | --- |
| 2.0 bpw | 25 | - |
| 2.25 bpw | 9 | - |
| 2.5 bpw | 200 | - |
| 2.75 bpw | 2 | - |
| 3.0 bpw | 68 | - |
| 4.0 bpw | 112 | - |
| **total** | 416 | 7876232832 B (ceiling 7876765312 B, slack 532480 B) |

| matrix | rate counts (bpw:count) |
| --- | --- |
| q | 2.5:44, 3.0:8 |
| k | 4.0:52 |
| v | 4.0:52 |
| agate | 2.5:42, 2.75:2, 3.0:8 |
| o | 3.0:44, 4.0:8 |
| mgate | 2.25:5, 2.5:47 |
| mup | 2.0:25, 2.25:4, 2.5:23 |
| mdown | 2.5:44, 3.0:8 |

### Exact tensor byte budget vs Honkware

| bucket | WELQ tensor bytes | Honkware ceiling B | slack B | status |
| --- | --- | --- | --- | --- |
| text linear matrices | 7876232832 | 7876765312 | 532480 | PASS |
| text layers (incl 208 norms) | 7879001728 | 7879534208 | 532480 | PASS |
| text layers + final norm | 7879015040 | 7879547520 | 532480 | PASS |
| lm_head INT6 tensor bytes | 1009027712 | 1009360644 | 332932 | PASS |
| embed_tokens BF16 tensor bytes | 2689662976 | 2689662976 | 0 | PASS |
| total text excl. vision | 11577705728 | 11578571140 | 865412 | PASS |

| item | result | detail | status |
| --- | --- | --- | --- |
| reloaded layers / matrices | 52 / 416 | 416/416 bit_error==0.0; repack equality 416/416; zero sidecars True | PASS |
| build layer files | 52 files; wall sum 6667.2 s | all bit_error 0; file bytes 7879452512 | PASS |
| finalize total file bytes | 11578174827 | ckpt files 54 + config | PASS |

## Step 2 — DFlash-2 assistant pack and quality showdown vs Honkware EXL3 2.5bpw

| file | file bytes | GiB | limit B | limit GiB | quant mats | raw tensors | quant B | raw B | reload | bit_error | BF16 reclaimed GiB | sha256 (16) | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt138/work/welq_muse_assistant_4bpw/muse_assistant_welq.safetensors | 1547521236 | 1.441 | 1986422374 | 1.85 | 47 | 34 | 1339871932 | 207591936 | True | 0.0 | 5.1649 | b8d7a90a5816f93a | PASS |

### Overall (11-domain frozen suite, identical BF16 teacher cache)

| model | Mean KL | Median KL | Top-1 % | PPL | delta PPL % | backend |
| --- | --- | --- | --- | --- | --- | --- |
| BF16 teacher | 0.0 | 0.0 | 100.0 | 2.2497596875413306 | 0.0 | reference |
| Honkware EXL3 2.5bpw | 0.1031973755898594 | 0.004165032412856817 | 92.56838387906198 | 2.2437750252941284 | -0.2660134004686787 | exllamav3-q4_35b |
| WELQ Muse 2.5bpw (exp138) | 0.09189462898549405 | 0.0034823280293494463 | 92.72017595489606 | 2.33165269025167 | 3.6400777898121683 | welq_packed_bf16_layer_major |

### Per-domain breakdown

| domain | tokens | Honk KL | Honk med KL | Honk Top-1 | Honk PPL | WELQ KL | WELQ med KL | WELQ Top-1 | WELQ PPL | KL winner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Agentic Coding | 3337 | 0.143085 | 0.003716 | 91.13 | 2.4155 | 0.122763 | 0.002855 | 91.07 | 2.4098 | WELQ |
| Code Editing | 3543 | 0.022284 | 0.001737 | 96.42 | 1.6693 | 0.021666 | 0.001757 | 95.77 | 1.7222 | WELQ |
| Code Generation | 3697 | 0.024896 | 0.001322 | 96.05 | 1.6805 | 0.025429 | 0.001268 | 95.94 | 1.7178 | Honkware |
| General Chat | 3115 | 0.161593 | 0.016772 | 89.37 | 3.0269 | 0.140080 | 0.015245 | 89.70 | 3.2860 | WELQ |
| Mathematics | 2824 | 0.024236 | 0.001165 | 97.03 | 1.9175 | 0.011549 | 0.000554 | 97.34 | 1.8870 | WELQ |
| Multi-Turn Chat | 3943 | 0.204185 | 0.029366 | 86.13 | 3.4943 | 0.195970 | 0.027509 | 86.81 | 3.6505 | WELQ |
| Short Chat | 1056 | 0.306205 | 0.062618 | 82.10 | 6.6911 | 0.293564 | 0.063260 | 82.29 | 7.3449 | WELQ |
| Tools (Multi-Step) | 2528 | 0.048303 | 0.000285 | 98.14 | 1.3094 | 0.038535 | 0.000214 | 98.26 | 1.3408 | WELQ |
| Tools (No-Call) | 3666 | 0.131076 | 0.009680 | 89.88 | 2.2524 | 0.120209 | 0.010177 | 90.53 | 2.4903 | WELQ |
| Tools (Parallel) | 1938 | 0.114372 | 0.003320 | 93.45 | 2.4376 | 0.094628 | 0.002699 | 93.34 | 2.6125 | WELQ |
| Tools (Single) | 2634 | 0.060098 | 0.002672 | 94.91 | 1.9783 | 0.042844 | 0.001940 | 95.10 | 1.9877 | WELQ |

### K=0 live decode: WELQ engine vs Honkware EXL3 (context probes)

| ctx | Honkware tok/s | Honk peak GiB | WELQ K=0 tok/s | WELQ ms/tok | WELQ peak alloc GiB | WELQ peak reserved GiB | K=0 beats Honkware |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 46.27 | 8.542 | 25.92 | 38.585 | 8.547 | 8.748 | FAIL |
| 2048 | 45.74 | 8.811 | 23.01 | 43.450 | 8.547 | 8.748 | FAIL |

## Step 3 — native gfx1201 engine, DFlash-2 lossless/speed and release gates

### HIP kernel resource audit (`-Rpass-analysis=kernel-resource-usage`)

| HIP source | compiled functions | private >0 | VGPR/SGPR spills | source sha256 (12) | status |
| --- | --- | --- | --- | --- | --- |
| muse_decode.hip | 18 | 0 | 0 | 05d45484e8ea | PASS |
| muse_mr.hip | 66 | 0 | 0 | c218dbd060d4 | PASS |
| gemv_col256.hip | 374 | 0 | 0 | 90ef2cb75790 | PASS |
| gemv_col256.hip | 382 | 0 | 0 | 90ef2cb75790 | PASS |
| **total** | 840 | 0 | 0 | - | PASS |

### Exact-FP32 engine decode parity

| prompt | prompt tokens | generated | greedy match vs FP32 ref | step0 cos | min cos | max logit diff | graph-vs-eager max abs | peak GiB | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 389 | 128 | 128/128 | 1.00000000 | 0.99999839 | 0.000589 | 0.0 | 12.974 | PASS |
| 1 | 557 | 128 | 128/128 | 0.99999905 | 0.99999756 | 0.000728 | 0.0 | 12.979 | PASS |

### DFlash-2 lossless greedy parity

| mode | DSpark thresh | prompts | tokens/prompt | greedy match | mean tau | mean K | mean draft ms | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dflash2_fixed_m8 | - | 2 | 128 | 256/256 | 4.0312 | 7.000 | 60.765 | PASS |
| dflash2_dspark | 0.3 | 2 | 128 | 256/256 | 1.8759 | 1.000 | 57.198 | PASS |

### Sampled Monte-Carlo parity (N=2000, T=1.0, top_p=0.95, top_k=64)

| mode | T | top_p | top_k | N | support | expected mass | accept rate | TV | top-5 max err | fallbacks | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| delta_proposal | 1.0 | 0.95 | 64 | 2000 | 1 | 1.0 | 1.0 | 0.000000 | 0.000000 | 0 | PASS |

### Engine decode / VRAM / prefill benchmarks

| case | ctx | KV | tokens | tok/s | ms/tok | peak alloc GiB | peak reserved GiB | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K=0 probe_zero_kv | 128 | bf16 | 128 | 25.92 | 38.585 | 8.547 | 8.748 | info |
| K=0 probe_zero_kv | 2048 | bf16 | 128 | 23.01 | 43.450 | 8.547 | 8.748 | info |
| K=0 probe_zero_kv | 8192 | bf16 | 128 | 21.19 | 47.189 | 8.547 | 8.748 | info |
| K=0 VRAM ctx2K | 2048 | bf16 | 128 | 23.10 | 43.285 | 8.492 | 8.631 | PASS |
| 64K VRAM probe | 65536 | int4 | - | - | - | 11.385 | 11.885 | PASS |
| K=0 live layer-major prefill+graph | 128 | bf16 | 128 | 25.85 | 38.679 | 11.385 | 11.885 | info |
| prefill (sequential_decode_prefill) | 2048 | bf16 | 2048 | 24.45 | - | 11.385 | 11.885 | info |

### DFlash-2 effective throughput (zero-KV context probe, 4 prompts x 64 tokens)

| ctx | temp | domain | prompt tokens | context mode | req tok | emitted tok | rounds | req tok/s | emit tok/s | tau | mean K | draft ms | peak GiB | DSpark |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | T0 | Coding | 128 | zero_kv_probe | 64 | 66 | 37 | 11.00 | 11.34 | 1.784 | 7.000 | 57.220 | 10.691 | fixed_m8 |
| 128 | T0 | Tools | 128 | zero_kv_probe | 64 | 66 | 37 | 10.96 | 11.30 | 1.784 | 7.000 | 57.435 | 10.691 | fixed_m8 |
| 128 | T0 | Math | 128 | zero_kv_probe | 64 | 66 | 37 | 10.94 | 11.28 | 1.784 | 7.000 | 57.542 | 10.691 | fixed_m8 |
| 128 | T0 | Chat | 128 | zero_kv_probe | 64 | 66 | 37 | 10.93 | 11.27 | 1.784 | 7.000 | 57.588 | 10.691 | fixed_m8 |
| 128 | T1.0 | Coding | 128 | zero_kv_probe | 64 | 68 | 25 | 16.10 | 17.10 | 2.720 | 7.000 | 57.320 | 10.691 | fixed_m8 |
| 128 | T1.0 | Tools | 128 | zero_kv_probe | 64 | 64 | 50 | 8.04 | 8.04 | 1.280 | 7.000 | 57.368 | 10.691 | fixed_m8 |
| 128 | T1.0 | Math | 128 | zero_kv_probe | 64 | 65 | 50 | 8.04 | 8.16 | 1.300 | 7.000 | 57.391 | 10.691 | fixed_m8 |
| 128 | T1.0 | Chat | 128 | zero_kv_probe | 64 | 64 | 46 | 8.74 | 8.74 | 1.391 | 7.000 | 57.379 | 10.691 | fixed_m8 |
| 2048 | T0 | Coding | 2048 | zero_kv_probe | 64 | 65 | 40 | 9.04 | 9.18 | 1.625 | 7.000 | 59.130 | 10.772 | fixed_m8 |
| 2048 | T0 | Tools | 2048 | zero_kv_probe | 64 | 64 | 59 | 6.13 | 6.13 | 1.085 | 7.000 | 59.136 | 10.772 | fixed_m8 |
| 2048 | T0 | Math | 2048 | zero_kv_probe | 64 | 64 | 59 | 6.13 | 6.13 | 1.085 | 7.000 | 59.136 | 10.772 | fixed_m8 |
| 2048 | T0 | Chat | 2048 | zero_kv_probe | 64 | 64 | 59 | 6.13 | 6.13 | 1.085 | 7.000 | 59.108 | 10.772 | fixed_m8 |
| 2048 | T1.0 | Coding | 2048 | zero_kv_probe | 64 | 65 | 17 | 21.16 | 21.49 | 3.824 | 7.000 | 58.972 | 10.772 | fixed_m8 |
| 2048 | T1.0 | Tools | 2048 | zero_kv_probe | 64 | 65 | 41 | 8.78 | 8.91 | 1.585 | 7.000 | 58.980 | 10.772 | fixed_m8 |
| 2048 | T1.0 | Math | 2048 | zero_kv_probe | 64 | 67 | 10 | 35.97 | 37.66 | 6.700 | 7.000 | 58.966 | 10.772 | fixed_m8 |
| 2048 | T1.0 | Chat | 2048 | zero_kv_probe | 64 | 64 | 64 | 5.62 | 5.62 | 1.000 | 7.000 | 58.941 | 10.772 | fixed_m8 |

| ctx | temp | n prompts | req tok/s | emit tok/s | tau | draft ms | peak GiB | K=0 tok/s | emit / K0 | >=150 & >=2.8x & <=14.5 GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | T0 | 4 | 10.96 | 11.30 | 1.784 | 57.446 | 10.691 | 25.92 | 0.44 | FAIL |
| 128 | T1.0 | 4 | 10.23 | 10.51 | 1.673 | 57.364 | 10.691 | 25.92 | 0.41 | FAIL |
| 2048 | T0 | 4 | 6.86 | 6.89 | 1.220 | 59.127 | 10.772 | 23.01 | 0.30 | FAIL |
| 2048 | T1.0 | 4 | 17.88 | 18.42 | 3.277 | 58.965 | 10.772 | 23.01 | 0.80 | FAIL |

### Serving, tests, source audit

| check | result | threshold | status |
| --- | --- | --- | --- |
| live welq serve --dflash2 --engram-offload ram | family=muse_glimmer_dense, spec=dflash2, dflash2=True, engram=ram; SSE status 200 nt 32 @ 1.50 tok/s | SSE + health PASS | PASS |
| pytest tests/test_exp138.py + all tests fast | 6 fast (+0 fail) + 1 GPU (+0 fail); allfast 39 pass | 100% pass | PASS |
| source audit / disk | 55 files, 0 forbidden imports/sys.path, disk free 67.74 GiB | 0 forbidden; >=55 GiB | PASS |

## Gate verdict table

| gate | result | threshold | status |
| --- | --- | --- | --- |
| 52/52 bit_error 0 zero-pickle safetensors; <= Honkware bytes/bucket | 416/416 bit_error 0, repack 416/416, zero sidecars; matrix bytes 7876232832/7876765312, lm_head 1009027712/1009360644, embed 2689662976/2689662976 | bit_error 0 & <= all ceilings | PASS |
| Assistant DFlash-2 4.0bpw WELQ pack | 1547521236 B <= 1986422374 B; bit_error 0; reload pass | <=1.85 GiB & bit_error 0 | PASS |
| 128/128 exact-FP32 engine parity x2 prompts | match 256/256; min logit cos 0.99999756; graph-vs-eager 0.0 | 256/256, cos>=0.99999, max abs diff 0 | PASS |
| DFlash-2 lossless greedy 256/256 x2 modes | dflash2_fixed_m8 256/256; dflash2_dspark 256/256 | 256/256 each | PASS |
| Sampled MC N=2000 T=1.0 TV<=0.03 | TV 0.000000, top-5 max err 0.000000, accept 1.0000 vs 1.0000 | TV<=0.03, 0 fallbacks | PASS |
| Quality dominance vs Honkware (Mean KL/Median KL/Top-1/PPL) | WELQ KL 0.091895 vs 0.103197; med 0.003482 vs 0.004165; Top-1 92.720% vs 92.568%; PPL 2.3317 vs 2.2438; domain KL wins 10/11; PPL miss (Mean KL/Median KL/Top-1 win) | beat all four metrics | FAIL |
| Live K=0 beats Honkware tok/s; <=11.0 GiB VRAM@2K | live ctx128 25.85 vs 46.27; probe ctx2048 23.01 vs 45.74; peak reserved 8.631 GiB | beat Honkware & <=11.0 GiB | FAIL |
| WELQ+DFlash effective >=150 tok/s (>=2.8x K=0) <=14.5 GiB | max emitted 18.42 tok/s; peak 10.772 GiB; ctx128/T0 11.3 (0.44x); ctx128/T1.0 10.5 (0.41x); ctx2048/T0 6.9 (0.30x); ctx2048/T1.0 18.4 (0.80x) | >=150, >=2.8x, <=14.5 GiB | FAIL |
| 64K INT4 VRAM <=14.8 GiB | peak reserved 11.885 GiB, alloc 11.385 GiB | <=14.8 GiB | PASS |
| Live welq serve --dflash2 --engram-offload ram SSE | nt 32 status 200 @ 1.50 tok/s | SSE + health PASS | PASS |
| HIP audit -Rpass-analysis 0 private/spills | 840 functions across 4 compiles, 0 private/spills | 0 private/spills | PASS |
| pytest fast + GPU + allfast | 6 fast + 1 GPU; allfast 39 pass | 100% pass | PASS |
| Source audit / disk | 0 forbidden imports/sys.path, 0 expandable_segments, disk 67.74 GiB | 0 forbidden; >=55 GiB | PASS |
| Protected v127/v128 snapshots + mtp/vision/v95 | v127/v128 47/47 files byte/mtime; mtp/vision/v95 MD5 unchanged | all unchanged | PASS |

## Protected assets (unchanged)

| protected asset | bytes/state | gate | status |
| --- | --- | --- | --- |
| v127 | 47 files / 23852860932 B | byte/mtime snapshot | PASS |
| v128 | 47 files / 21839502200 B | byte/mtime snapshot | PASS |
| mtp_welq | 452803836 B md5 3daf20e4f3618781fcfceda39dbce2e9 | unchanged | PASS |
| vision_welq | 893244337 B md5 23db3f26649d4aed0485fa40c8f5e43e | unchanged | PASS |
| v95 | 1742135475 B md5 d61571d4b6bd044944ffb57624b7d65d | unchanged | PASS |

Reproduce: `step0_meta138.py`, `step0_arch_parity138.py`, `step0_build_eval138.py`,
`step0_build_cal138.py`, `step1_sens138.py`, `allocate138.py`, `step1_assets138.py`,
`step1_build138.py`, `step1_finalize138.py`, `step1_teacher138.py`, `step2_download_assets138.py`,
`step2_pack_assistant138.py`, `step2_eval_welq138.py`, `step2_eval_honkware138.py`,
`step2_kernel_audit138.py`, `step3_engine_parity138.py`, `step3_mr_parity138.py`,
`step3_dflash_lossless138.py`, `step3_engine_bench138.py`, `step3_dflash_bench138.py`,
`step3_server138.py`, `step3_pytest138.py`, `step3_source_audit138.py`,
`protected_md5_138.py`, `make_tables138.py`.
