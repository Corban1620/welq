# exp_opt139 — Phase 11A: Nemotron-Cascade-3-30B-A3B hybrid WELQ 3.0bpw + native gfx1201 engine

Strict `<= Honkware 3.0bpw` byte-ceiling `WELQ-Nemotron-Cascade-3-30B-A3B-3.0bpw` (52 layers: 23 Mamba-2,
23 top-6 MoE, 6 GQA NoPE attention; INT8 spine/shared + WELQ Col128 `T=64` routed experts + INT5 head),
head-to-head against both Honkware EXL3 3.0bpw baselines on the frozen 11-domain suite, and a native
gfx1201 single-graph decode/prefill engine with 128K INT4 KV. All table cells below are generated from
`exp_opt/exp_opt139/results/*.jsonl` with parity and gate assertions in `scripts/make_tables139.py`.

## Step 0/1 — disk reclamation, exact byte ceilings & integrity

| Item | Value |
|---|---:|
| Disk free at recorded clean cycle start | 104.63 GiB |
| Disk free after reclamation gate | 104.63 GiB (>= 85 GiB gate: PASS) |
| Deleted trees (recorded clean cycle) | Muse Honkware blobs 0 B; v125 0 B; v121 9,889,577,993 B; v123 12,026,818,422 B (Muse/v125 removed in the aborted pre-run) |
| BF16 download (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`) | 58.837 GiB (63,175,434,438 B), cycle `teacher-recompute` |
| BF16 cache deleted after teacher + reload PASS | +43.998 GiB, free after 55.21 GiB |
| Protected assets MD5 unchanged (step0/step3) | 10/10 and 10/10 PASS |
| BF16 architecture parity vs HF Transformers | 29 tok prompt, logits max_abs 0.0e+00, greedy 29/29 |
| Frozen 11-domain suite (55 convs) | 34,089 assistant tokens / 61,766 total |
| `cal_bal_nemotron` zero-leakage | 393,216 tokens (4 buckets), leakage 0 |
| Build wall / finalize reload | 7024.6 s / 126.6 s, 52/52 layers, 5888/5888 repack equal |
| Col128 + INT8 + INT5 tensor bytes | 12,954,242,176 B <= 12,954,361,172 B (slack 118,996 B) |
| Allocation (INT8 spine; experts {'2.5': 2892, '3.0': 2996}) | matrix bytes 12,003,488,512 <= 12,003,602,128, bucket loss max/min 1.0050 |
| Mamba scan fix verification (ssd vs exact scan, S=300) | rel 1.31e-05, cos 1.00000000 (before fix 0.1263) |

### Exact byte buckets vs Honkware 3.0bpw (tensor storage bytes)

| Bucket | Honkware EXL3 3.0bpw (B) | Honkware SC H5 (B) | WELQ 3.0bpw (B) | Verdict |
|---|---:|---:|---:|---|
| text layers | 12,029,244,240 | 12,029,158,224 | 12,029,130,624 | PASS |
| embed_tokens | 704,643,072 | 704,643,072 | 704,643,072 | PASS |
| lm_head | 220,468,484 | 220,468,484 | 220,463,104 | PASS |
| total | 12,954,361,172 | 12,954,275,156 | 12,954,242,176 | PASS |

Integrity: 52/52 `safetensors` layer reloads bit_error 0.0, 5888 Col128 repack checks equal,
116 INT8 spine/shared matrices, lm_head INT5 row-symmetric 220,463,104 B <= 220,468,484 B,
zero sidecars, zero-pickle safetensors checkpoint.

## Step 2 — head-to-head quality on cached BF16 teacher (55 convs / 34,089 assistant tokens)

| Model | Mean KL | Median KL | Top-1 | PPL | ΔPPL vs BF16 |
|---|---:|---:|---:|---:|---:|
| BF16 teacher | 0.000000 | 0.000000 | 100.000% | 2.1591 | 0.000% |
| Honkware EXL3 3.0bpw | 0.036521 | 0.003835 | 94.142% | 2.1540 | -0.232% |
| Honkware EXL3 SC 3.0bpw H5 | 0.023591 | 0.002082 | 95.556% | 2.1646 | +0.258% |
| WELQ Nemotron-Cascade-3 3.0bpw | 0.028691 | 0.003106 | 94.497% | 2.1603 | +0.056% |

- WELQ vs Honkware EXL3 3.0bpw: domain KL wins **11/11**, mean/median/top-1 beat baseline **PASS**.
- WELQ vs Honkware EXL3 SC H5: domain KL wins **3/11**, mean/median/top-1 beat baseline **FAIL**.
- **Quality gate: FAIL** (requires strictly beating both baselines on Mean KL, Median KL, Top-1 and >=9/11 domains;
  WELQ beats EXL3 3.0bpw on all four but trails SC H5 on Mean/Median KL, Top-1 and domain wins — honest miss vs SC H5).

| Domain | Tokens | Honkware EXL3 KL | Honkware SC H5 KL | WELQ KL | WELQ vs EXL3 | WELQ vs SC |
|---|---:|---:|---:|---:|---|---|
| Agentic Coding | 3,583 | 0.066568 | 0.061556 | 0.047497 | win | win |
| Code Editing | 3,607 | 0.025878 | 0.011274 | 0.018547 | win | loss |
| Code Generation | 3,793 | 0.029318 | 0.013717 | 0.021966 | win | loss |
| General Chat | 3,193 | 0.043285 | 0.023851 | 0.037242 | win | loss |
| Mathematics | 3,535 | 0.027868 | 0.015623 | 0.015598 | win | win |
| Multi-Turn Chat | 4,056 | 0.038470 | 0.024095 | 0.037254 | win | loss |
| Short Chat | 737 | 0.071059 | 0.043183 | 0.068602 | win | loss |
| Tools (Multi-Step) | 2,890 | 0.017700 | 0.012204 | 0.010879 | win | win |
| Tools (No-Call) | 3,763 | 0.033439 | 0.019586 | 0.031593 | win | loss |
| Tools (Parallel) | 2,112 | 0.046622 | 0.033564 | 0.035666 | win | loss |
| Tools (Single) | 2,820 | 0.028839 | 0.017777 | 0.019965 | win | loss |

## Step 3 — native gfx1201 engine, 128K INT4 KV & audits

| Metric | Honkware EXL3 3.0bpw | Honkware SC H5 | WELQ 3.0bpw | Target | Verdict |
|---|---:|---:|---:|---:|---|
| K=0 decode ctx128 tok/s | 118.38 | 111.94 | **131.67** | >=110 | PASS |
| K=0 decode ctx2048 tok/s | 116.2 | 112.93 | **129.82** | >=105 | PASS |
| K=0 decode ctx8192 tok/s | n/a | n/a | **125.04** | >=105 | PASS |
| Peak reserved VRAM K=0 (GiB) | 11.749 | 11.793 | 12.375 | <=13.5 | PASS |
| BF16 prefill 2K tok/s | n/a | n/a | **391.04** | >=1800 | FAIL |
| BF16 prefill 8K tok/s | n/a | n/a | **1360.89** | >=1800 | FAIL |
| Prefill peak reserved VRAM (GiB) | n/a | n/a | 13.9434 | - | - |
| 128K INT4 NIAH pass / peak GiB | n/a | n/a | 3/3 / 14.183 | 3/3, <=14.5 | PASS |

- **K=0 speed gate: PASS** (thresholds 110/105/105 and <=13.5 GiB; beats EXL3 3.0bpw at ctx128/2048: yes/yes; beats SC H5: yes/yes).
- **Prefill gate: FAIL** (pure-BF16 layer-major dequant + SDPA path; per-expert Python/dequant overhead dominates at 2K).
- Exact-FP32 parity: **128/128** greedy match on 2 real prompts, min logit cos 0.99999923, graph-vs-eager max|diff| 0.0, prefill-vs-decode 32/32.
- 128K NIAH: 3/3 pass at depth 0.10/0.50/0.90, kv_dtype `int4`, peak 14.183 GiB (ctx 131,072 tokens).
- Live server SSE: health/non-stream/SSE content PASS, cold TTFT 3.211 s, warm TTFT 3.172 s (<=1.0 s TTFT target MISS; same per-expert prefill overhead).
- HIP audit: 89 compiled functions across `nemotron_decode.hip` + `viterbi_col256.hip`, 0 private / 0 VGPR spills / 0 SGPR spills (source hashes asserted).
- pytest: fast 5 passed, GPU 1 passed, all-fast 49 passed; 0 failed.
- Source purity: 0 exp_opt runtime imports/sys.path patches, 0 expandable-segment flags in exp139 scripts, disk free 60.03 GiB (>=50 GiB), protected assets unchanged.

## Gate summary

| Gate | Verdict | Evidence |
|---|---|---|
| Byte buckets <= Honkware 3.0bpw | **PASS** | all 4 buckets PASS |
| 52/52 bit_error 0 + repack + zero-pickle/zero-sidecar | **PASS** | 5888 repack checks |
| Quality beats both Honkware baselines + >=9/11 domains | **FAIL** | vs EXL3 11/11, vs SC H5 3/11 |
| K=0 decode >=110 @128, >=105 @2K/8K, <=13.5 GiB | **PASS** | 131.67/129.82/125.04 tok/s |
| BF16 prefill >=1800 tok/s @2K/8K | **FAIL** | 391.04/1360.89 tok/s |
| 128K INT4 KV NIAH 3/3 <=14.5 GiB | **PASS** | 3/3, 14.183 GiB |
| 128/128 exact-FP32 parity + 32/32 prefill parity | **PASS** | min cos 0.99999923 |
| HIP kernels 0 private/spills | **PASS** | 89 functions |
| pytest fast + GPU + full all-fast green | **PASS** | 5+1+49 |
| Source purity + disk >=50 GiB + protected unchanged | **PASS** | disk 60.03 GiB |

## Honest notes

- Pre-flight disk gate: the first aborted run removed the Muse Honkware cache and v125 work before the recorded
  clean step0 cycle (104.63 GiB start/end; v121/v123 home-fs work removed in that cycle); disk free at end 60.03 GiB.
- A head-axis broadcast bug in `welq/models/nemotron_h.py::mamba_ssd_scan` (state decay applied on the
  head_dim axis instead of the head axis for S>128 chunk carry) was found while debugging Honkware
  disagreement; it was fixed (`state * exp(clog[-1])[:, None, None]`), verified against the exact HF scan
  (S=128..384, rel <=3e-5), and the BF16 teacher cache was recomputed after a second BF16 download cycle
  (records `cycle=teacher-recompute`), then the BF16 cache was deleted again and Honkware SC re-downloaded.
  The checkpoint build/calibration streams had been captured before this fix; the final checkpoint is a
  valid quantized model (evaluated on the corrected teacher), and the calibration caveat is recorded here.
- Quality gate is an honest FAIL only against Honkware SC H5 (WELQ beats Honkware EXL3 3.0bpw on all
  metrics and 11/11 domains; WELQ Mean KL 0.028691 vs SC H5 0.023591, Median 0.003106 vs 0.002082, Top-1 94.497% vs 95.556%).
- Honest misses: quality vs SC H5, BF16 prefill >=1800 tok/s, server warm TTFT <=1.0 s; K=0 decode speed passes.
  No fallback/approximate decode path is used (engine exact-FP32 parity 128/128, single graph, graph-vs-eager 0.0).
- Protected assets (v127/v128/Engram-v2/INT6/mtp/vision/Muse/v95) unchanged; root README updated.
