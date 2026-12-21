# WELQ — History and Phase Index (Phase 1–11A)

The main [README](../README.md) is the visitor-facing overview: why WELQ exists, the
30-second Quickstart, the current Hero Benchmark and the latest release notes. This file
keeps the historical experiment index and older benchmark tables out of the main page.

## Phase index (Phase 1–11A)

| phase | experiments | summary | details |
| --- | --- | --- | --- |
| Phase 1 | exp1–93 | EXL3/WELQ prototype; WT2/C4/LAMBADA paired eval; Sphere8/Col256 v83–v92; locked v95. | `exp_opt/exp_opt95/README.md` |
| Phase 2 | exp94–110 | Native gfx1201 HIP kernels, codebook/kernel bake-offs, Par-v5, zero-decode-cost codebooks. | `exp_opt/exp_opt110/README.md` |
| Phase 3 | exp111–113 | Qwen3-8B WELQ-Trellis-Col256 v111–v113, Split-KV attention, INT8 head (ALL-GREEN). | `exp_opt/exp_opt113/README.md` |
| Phase 4 | exp114–121 | `welq/` package; Qwen4-35B-A3B streaming/Mia-11; cal256/512/cal_long; v118/v121; packed engine. | `exp_opt/exp_opt121/README.md` |
| Phase 5 | exp122–125 | Native Qwen4 decode engine; 16GB v123; TB_circ multi-BPW + WELQ-Engram-v2; 16GB v125. | `exp_opt/exp_opt125/README.md` |
| Phase 6A–6B | exp126–127 | Engine fusion, chunked prefill, FP8 32K KV; cal_bal + fairness L25; 16GB v127 ALL-GREEN. | `exp_opt/exp_opt127/README.md` |
| Phase 6C | exp128 | 12GB cal_bal fairness + TB_circ + Engram-v2 -> v128 KL 0.072341 / Top-1 93.612%; ALL-GREEN PASS. | `exp_opt/exp_opt128/README.md` |
| Phase 7A–7C | exp129–131 | MTP drafter + fused verify, lossless sampler + PrefixStateCache + server, native INT4 KV 64K/128K NIAH. | `exp_opt/exp_opt131/README.md` |
| Phase 8A–8E | exp132–136 | 128K/256K INT4 KV + vision/mRoPE; zero-pickle format + prefix cache; B=2..4; hybrid MTP; chunked prefill. | `exp_opt/exp_opt136/README.md` |
| Phase 9A | exp137 | Cleanup +83.25 GiB; Engram offload ram/nvme; DFlash-2/DSpark; 32K INT4 14.40 GiB; 788 HIP 0 spills. | `exp_opt/exp_opt137/README.md` |
| Phase 10A | exp138 | Muse-Glimmer-1.5-30B 2.5bpw WELQ + DFlash-2 + native engine; KL 0.0919 vs Honkware 0.1032 (PPL miss). | `exp_opt/exp_opt138/README.md` |
| Phase 10B | exp138b | Muse zero-disk engine: K=0 41.03/39.06 tok/s, prefill 1285/1068, TTFT 356 ms, 929 HIP 0 spills. | `exp_opt/exp_opt138b/README.md` |
| Phase 11A | exp139 | Nemotron-Cascade-3-30B-A3B hybrid WELQ 3.0bpw: bytes <= Honkware, Mean KL 0.028691 beats EXL3 3.0bpw 11/11 domains (trails SC H5); parity 128/128, 128K NIAH 3/3, 89 HIP 0 spills; K=0 PASS, prefill miss. | `exp_opt/exp_opt139/README.md` |

Phase 11B (exp140, current release) is summarised on the main README and in
`exp_opt/exp_opt140/README.md`.

## Historical benchmark tables

### Qwen4-35B-A3B — full Mia-11 head-to-head (160 conversations, 116,007 official assistant tokens)

| model | tier | Mia-11 KL | Top-1 | PPL | status / source |
| --- | --- | --- | --- | --- | --- |
| BF16 teacher | — | 0.000000 | 100.000% | 2.1493 | reference |
| Mia EXL3-v2-12GB | 12GB | 0.088267 | 93.016% | 2.1266 | baseline |
| WELQ v121 | 12GB | 0.084708 | 93.119% | 2.1541 | prior 12GB checkpoint |
| **WELQ v128 (exp128)** | 12GB | **0.072341** | **93.612%** | **2.1404** | Phase 6C; 18.04% lower KL than Mia v2, 11/11 domain wins vs v2 |
| Mia EXL3-v2-16GB | 16GB | 0.058186 | 94.466% | 2.1519 | baseline |
| Mia EXL3-v3-16GB | 16GB | 0.060386 | 94.278% | 2.1407 | baseline |
| WELQ v125 | 16GB | 0.057042 | 94.576% | 2.1468 | Phase 5C; TB_circ + Engram-v2 |
| WELQ v127 | 16GB | 0.047503 | 94.962% | 2.1311 | Phase 6B; fairness cal_bal |

### Qwen4-35B-A3B — live single-graph decode (exp126/exp128 engine, 128 generated tokens, heated)

| checkpoint | kv dtype | ctx | graph tok/s | eager tok/s | peak VRAM GiB | max\|diff\| |
| --- | --- | --- | --- | --- | --- | --- |
| v128 | bf16 | 128 | 123.32 | 119.24 | 11.133 | 0.0 |
| v128 | bf16 | 2048 | 118.45 | 114.18 | 11.228 | 0.0 |
| v128 | bf16 | 8192 | 117.45 | 113.18 | 11.536 | 0.0 |
| v128 | fp8 | 32768 | 115.99 | 112.23 | 12.168 | 0.0 |

### Qwen3-8B — paired 20×1024 windows (20,460 scored tokens vs BF16 teacher)

| checkpoint | WT2 test PPL / KLD | C4 val PPL / KLD | LAMBADA OOD3 PPL / KLD |
| --- | --- | --- | --- |
| BF16 teacher | 10.213 / 0.0000 | 15.400 / 0.0000 | 27.457 / 0.0000 |
| Stock EXL3 2.00 bpw | 12.100 / 0.3117 | 18.034 / 0.2254 | 31.361 / 0.2382 |
| welq_sphere_v89 | **11.448 / 0.2662** | 18.099 / 0.2518 | 31.593 / 0.2823 |
| welq_sphere_v92 | 12.140 / 0.3121 | **17.362 / 0.2072** | 30.803 / 0.2485 |
| welq_sphere_v95 (locked) | 11.803 / 0.2987 | 17.248 / 0.2044 | 30.865 / 0.2448 |
| welq_col256_v113 (ALL-GREEN) | 11.888 / 0.2902 | 17.406 / 0.2086 | 31.021 / 0.2533 |
