# Wavefront Entangled Lattice Quantisation (WELQ) for LLMs

Strictly-packed ~2.0-3.0 bpw weight quantization for LLMs on a single AMD RX 9070 XT (gfx1201, 16 GB VRAM):
native gfx1201 HIP decode kernels, multi-BPW Col256/Col128 trellis codecs, and full Qwen3-8B (2.0 bpw),
Qwen4-35B-A3B (12GB/16GB tiers) and Nemotron-Cascade-3-30B-A3B (3.0 bpw) packed checkpoints with live
`B=1` decode engines. Across **140 phases/experiments**, all under `exp_opt/` (`exp_opt1` … `exp_opt139`,
including `exp_opt138b`).

## Latest result — Phase 11A (exp139, Nemotron-Cascade-3-30B-A3B hybrid WELQ 3.0bpw + native engine)

First hybrid Mamba-2 + top-6 MoE + GQA NoPE model (52 layers = 23 Mamba-2 + 23 MoE + 6 attention): INT8
spine/shared, WELQ Col128 `T=64` routed experts (P2B16, blend05, mult 1.04), INT5 head, strict `<= Honkware
3.0bpw` bytes, frozen 11-domain head-to-head (55 convs / 34,089 assistant tokens), native single-graph engine.
Tables generated from `exp_opt/exp_opt139/results/*.jsonl` with parity/gate assertions.

| metric | Honkware EXL3 3.0bpw | Honkware SC H5 | WELQ 3.0bpw | target | verdict |
| --- | --- | --- | --- | --- | --- |
| Mean KL | 0.036521 | 0.023591 | **0.028691** | beats both | MISS (beats EXL3, trails SC) |
| Median KL | 0.003835 | 0.002082 | **0.003106** | beats both | MISS |
| Top-1 | 94.142% | 95.556% | **94.497%** | beats both | MISS |
| Domain KL wins | — | — | **11/11 vs EXL3, 3/11 vs SC** | >=9/11 both | MISS |
| PPL (BF16 2.1591) | 2.1540 (-0.23%) | 2.1646 (+0.26%) | 2.1603 (+0.06%) | — | — |
| Tensor bytes vs ceiling | — | — | **12,954,242,176 <= 12,954,361,172** | <= Honkware | **PASS** |
| K=0 ctx128/2048/8192 tok/s | 118.38/116.2/— | 111.94/112.93/— | **131.67/129.82/125.04** | >=110/105/105 | PASS |
| Prefill 2K/8K tok/s | — | — | **391.04/1360.89** | >=1800 | MISS |
| 128K INT4 NIAH | — | — | **3/3, peak 14.183 GiB** | 3/3, <=14.5 GiB | **PASS** |

- **PASS gates:** byte buckets (`12,954,242,176` B <= `12,954,361,172` B), 52/52 bit_error 0 + 5888 repack checks + zero-pickle/zero-sidecar, exact-FP32 parity **128/128** (min cos 0.99999923, graph-vs-eager 0.0, prefill-vs-decode 32/32), K=0 decode **131.67/129.82/125.04 tok/s** (targets 110/105/105, peak 12.375 GiB), 128K INT4 NIAH **3/3** (peak 14.183 GiB), **89 HIP funcs 0 private/spills**, pytest 5+1+49 pass, protected assets unchanged, disk free 60.03 GiB.
- **Honest misses:** quality gate MISS (beats Honkware EXL3 3.0bpw on all metrics and 11/11 domains; trails SC H5 Mean KL 0.028691 vs 0.023591, Median 0.003106 vs 0.002082, Top-1 94.497% vs 95.556%); BF16 prefill 391.04/1360.89 tok/s vs >=1800; server SSE works (warm TTFT 3.172 s vs <=1.0 s).
- Mamba scan fix: a head-axis broadcast bug in `welq/models/nemotron_h.py::mamba_ssd_scan` (S>128 chunk carry)
  was fixed and verified vs exact HF scan (rel <=3e-5); teacher cache recomputed after a second BF16 download
  cycle (BF16 deleted again) and Honkware SC re-downloaded. Checkpoint build calibration predates the fix;
  final checkpoint was evaluated on the corrected BF16 teacher. Full tables: `exp_opt/exp_opt139/README.md`.

Prior 12GB quality release: Phase 6C exp128 v128 (see table below and `exp_opt/exp_opt128/README.md`).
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
### Qwen4-35B-A3B — live single-graph decode (unchanged exp126 exp128 engine, 128 generated tokens, heated)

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

## Method / current pipeline

- **Qwen4 codec/quant:** Col256 `V2` `TB_circ` (32-step), rates 2.0/2.5/3.0/4.0 bpw,
  `bit_error == 0.0`; zero-leakage 4-bucket `cal_bal_qwen4`, equal-bucket Hessians
  (`H_seq = 0.8 H_q + 0.2 H_t`), min-max fairness allocation vs Mia byte ceilings.
- **Nemotron-Cascade-3 (exp139):** INT8 spine/shared, WELQ Col128 `T=64` (P2B16, blend05, mult 1.04)
  routed experts 2.5/3.0 bpw, INT5 row-symmetric head, `cal_bal_nemotron` 4×48×2048 zero-leakage,
  exact `<= Honkware 3.0bpw` buckets; native gfx1201 graph engine (Mamba-2 conv/SSM, GQA attention,
  router top-6, Col128 expert GEMV, INT5 head, BF16 prefill + 128K INT4 KV).
- **Expert solver:** block-LDLQ + `P2B16`/`P4aB16` GH-BCD, `blend05`, `mult=1.04`,
  `p=1.0`, `n_prior=2048`; exact BF16 HC/router/norms preserved (Qwen4) / exact dt rows + fixed norms (Nemotron).
- **Engine:** pure native gfx1201 HIP kernels for all B=1 decode ops in one `hipGraphExec_t`
  (dynamic pos/KV, bf16/fp8/int4 KV, chunked prefill, shared BF16 Qwen4 vision + mRoPE, fused
  sampler), `welq convert|pull` safetensors and `welq serve` (Qwen4/Muse/Nemotron dispatch).

## Repository layout

- `exp_opt/exp_opt1` … `exp_opt/exp_opt139/` — all experiments (`scripts/`, `results/`, generated
  `README.md`); `exp_opt/exp_opt2/fastcore/` shared speed infrastructure.
- `welq/` — production package (`quant/`, `codebooks/`, `kernels/`, `models/`, `eval/`, `engine/`, `cli.py`, `server.py`).
- Nemotron modules: `welq/models/nemotron_h.py`, `welq/quant/{col128_quant,nemotron_packed}.py`,
  `welq/codebooks/col128.py`, `welq/engine/{nemotron_engine,nemotron_prefill,nemotron_cli}.py`,
  `welq/kernels/nemotron_decode.hip`; Qwen4/Muse engine modules unchanged.
- Each experiment `results/*.jsonl` is the durable record; README tables are generated programmatically.

## Evaluation protocol

- **Quality:** paired 20×1024 WT2/C4/LAMBADA (Qwen3-8B), frozen Mia-11 160 conv / 116,007 tokens (Qwen4),
  frozen 11-domain 55 conv / 34,089 assistant tokens (Nemotron) vs cached BF16 teacher logprobs, fixed byte ceilings.
- **Engine gates:** exact-FP32 parity, graph-vs-eager max|diff|=0, heated K=0 throughput/VRAM, BF16 prefill,
  128K INT4 NIAH, warmed SSE TTFT, 0 private/spills across compiled HIP functions.

## Phase index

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

## Status and honest limitations

- Latest: exp139 Phase 11A Nemotron-Cascade-3-30B-A3B WELQ 3.0bpw. Byte buckets strict <= Honkware 3.0bpw, 52/52 bit_error 0, Mean KL 0.028691 / Median 0.003106 / Top-1 94.497% vs EXL3 3.0bpw 0.036521/0.003835/94.142% (11/11 domains) and SC H5 0.023591/0.002082/95.556% (3/11 domains) — honest quality miss vs SC H5.
- exp139 engine: exact-FP32 parity 128/128 (min cos 0.99999923), 128K INT4 NIAH 3/3 peak 14.183 GiB, K=0 131.67/129.82/125.04 tok/s (targets 110/105/105), BF16 prefill 391.04/1360.89 tok/s (target 1800) and server warm TTFT 3.172 s (target <=1.0 s) are honest misses; K=0 speed PASS; 89 HIP functions 0 private/spills, pytest green, 0 exp_opt runtime imports.
- Mamba scan fix + second BF16 download cycle documented in `exp_opt/exp_opt139/README.md`; checkpoint calibration predates the fix.
- Protected assets: v127/v128 snapshots (47/47 files incl. Engram-v2 + INT6 lm_head), `mtp_welq.pt` MD5
  `3daf20e4f3618781fcfceda39dbce2e9`, `vision_welq.pt` MD5 `23db3f26649d4aed0485fa40c8f5e43e`, Muse checkpoints,
  v95 MD5 `d61571d4b6bd044944ffb57624b7d65d` unchanged; exp139 touched only welq/ (nemotron modules/kernels/registry/CLI/server) + tests + exp_opt139.
- Mia v3-12GB full eval and live decode remain unmeasured (exp128 disk rule); H_cal SQNR wins do not reliably transfer
  to held-out PPL/KLD, so all decisions use end-to-end paired eval.

## License

AGPL-3.0 — see `LICENSE`.
