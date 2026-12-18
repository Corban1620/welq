# Wavefront Entangled Lattice Quantisation (WELQ) for LLMs

Strictly-packed ~2.0 bpw weight quantization for LLMs on a single AMD RX 9070 XT
(gfx1201, 16 GB VRAM): native gfx1201 HIP decode kernels, multi-BPW Col256 trellis
codecs, and full Qwen3-8B (2.0 bpw) / Qwen4-35B-A3B (12GB and 16GB tiers) packed
checkpoints with a live `B=1` decode engine. Across **129 experiments**, all under
`exp_opt/` (`exp_opt/exp_opt1` … `exp_opt/exp_opt129`).

## Latest result — Phase 7A (exp129, engine & serving only)

No backbone re-quantisation; protected checkpoints `v113`/`v95` and snapshots
`v127/v128/v125/v121/v118/v123` unchanged. All tables are generated from
`exp_opt/exp_opt129/results/*.jsonl` with exact cell-parity assertions.

- **Step 0 fixes:** direct BF16/FP8 QSA KV writes (FP8 smoke |ΔKL| 0.000644 ≤0.001),
  exact 2.75 bpw `ri==3` dequant parity (min cos 0.9999985), short-prompt (`T<=48`)
  native-decode path: 22-token TTFT **183.0/178.7 ms** (v127/v128, ≤220; max|diff| 0.0);
  K=0 ctx128 **121.11/123.97 tok/s**; chunk256 prefill **1572/1594 tok/s** (v127
  2K/8K; v128 1588/1657); v127 32K fp8 peak **13.9834 GiB**.
- **Step 1 shared MTP:** `work/mtp_welq.pt` **452,803,836 B** ≤455,178,792 B,
  `bit_error==0.0`, repack/zero-leakage PASS; 4.0 bpw TB_circ experts+spine, exact
  BF16 fc/router/norms, INT8 HC/indexer; 32-step parity logit cos **0.99866 mean /
  0.99500 min**, top-1 **32/32**. **Honest miss:** full draft graph **0.8793 ms/draft**
  vs ≤0.85 target (shared INT6 lm_head alone ~0.62 ms at ~617 GB/s; block ~0.25 ms).
- **Step 2 verify + rollback:** fused M=2/3/4 path, on-GPU expert dedup, 1-slot backup
  **66,179,080 B (63.11 MiB ≤65 MiB)** + fast exact state replay (rejection rollback
  **1.02 ms** vs 16.57 ms old K=0 rerun; pre-step 12.4 µs). **Lossless 384/384 for
  K=1/2/3 on BOTH v127 and v128 (6/6)**; v127+MTP 32K fp8 **14.748/14.807 GiB**;
  535 HIP functions audited **0 private / 0 spills**.
- **Release speed gate PASS:** best-K Coding/JSON ≥145 tok/s on every ckpt/ctx (up to
  **224.85 tok/s**, ≥1.20× K=0, ≥1.75× Mia); best K=3 average beats K=0 on all 3 workloads.
- **Step 3 server:** `welq/server.py` OpenAI `/v1/models` + streaming/non-stream
  `/v1/chat/completions` PASS (tools/reasoning_effort/sampling), loopback TTFT 0.515 s,
  decode 188.2 tok/s; full tables in `exp_opt/exp_opt129/README.md`.

### Prior quality record — Phase 6C (exp128, 12GB tier)

WELQ **v128** (40 layers, 32-step `TB_circ`, `cal_bal_qwen4` fairness, locked L25 recipe,
exact BF16 HC/router/norms, WELQ-Engram-v2 + INT6 lm_head): **10.148 GiB**, 40/40
`bit_error==0.0`, 410 repack checks, zero sidecars/leakage; Mia-11 full KL **0.072341** /
Top-1 **93.612%** / PPL **2.1404** (18.04% lower KL than Mia v2-12GB, 11/11 domain wins);
engine parity 128/128, graph max|diff| 0.0, **ALL-GREEN PASS** (`exp_opt/exp_opt128/README.md`).

### Qwen4-35B-A3B — full Mia-11 head-to-head (160 conversations, 116,007 official assistant tokens)

| model | tier | Mia-11 KL | Top-1 | PPL | status / source |
| --- | --- | --- | --- | --- | --- |
| BF16 teacher | — | 0.000000 | 100.000% | 2.1493 | reference |
| Mia EXL3-v2-12GB | 12GB | 0.088267 | 93.016% | 2.1266 | baseline |
| Mia EXL3-v3-12GB | 12GB | unmeasured | unmeasured | unmeasured | disk skip (14.86 GiB free < 40 GiB); ceilings match v2 |
| WELQ v121 | 12GB | 0.084708 | 93.119% | 2.1541 | prior 12GB checkpoint |
| **WELQ v128 (exp128)** | 12GB | **0.072341** | **93.612%** | **2.1404** | Phase 6C; 18.04% lower KL than Mia v2, 11/11 domain wins vs v2 |
| Mia EXL3-v2-16GB | 16GB | 0.058186 | 94.466% | 2.1519 | baseline |
| Mia EXL3-v3-16GB | 16GB | 0.060386 | 94.278% | 2.1407 | baseline |
| WELQ v125 | 16GB | 0.057042 | 94.576% | 2.1468 | Phase 5C; TB_circ + Engram-v2 |
| WELQ v127 | 16GB | 0.047503 | 94.962% | 2.1311 | Phase 6B; fairness cal_bal |

### Qwen4-35B-A3B — live single-graph decode (unchanged exp126 exp128 engine, 128 generated tokens, heated)

| checkpoint | kv dtype | ctx | graph tok/s | eager tok/s | peak VRAM GiB | max|diff| |
| --- | --- | --- | --- | --- | --- | --- |
| **v128** | bf16 | 128 | **123.32** | 119.24 | 11.133 | 0.0 |
| **v128** | bf16 | 2048 | **118.45** | 114.18 | 11.228 | 0.0 |
| **v128** | bf16 | 8192 | **117.45** | 113.18 | 11.536 | 0.0 |
| **v128** | fp8 | 32768 | **115.99** | 112.23 | 12.168 | 0.0 |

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

- **Qwen4 codec:** Col256 `V2` trellis with circular tail-biting (`TB_circ`, 32-step wrap),
  per-tile scales, rate set `{2.0 bpw L=10 LUT128, 2.5 bpw L=9 LUT1024, 3.0 bpw L=8 LUT1024,
  4.0 bpw spine L=8 LUT1024}`; `bit_error == 0.0` on every tensor.
- **Qwen4 quantization:** zero-leakage 4-bucket `cal_bal_qwen4` (800,000 tokens; official
  Qwen4 chat template), equal-bucket Hessians with `H_seq = 0.8 H_q + 0.2 H_t`, min-max
  fairness `S_e = (0.5·mean_d(p_e,d) + 0.5·max_d(p_e,d))·trace(W_e H_e W_eᵀ)`, upward
  allocation from the 2.0-bpW floor with carry-slack byte accounting vs Mia ceilings.
- **Expert solver:** block-LDLQ + `P2B16`/`P4aB16` GH-BCD, `blend05` post-BCD scaling,
  `mult=1.04`, `p=1.0`, `n_prior=2048`; exact BF16 HC/router/norms preserved.
- **Engram / head:** 66 B/row WELQ-Engram-v2 (Had128 + V2 trellis 4-bpW, 10,560,236,544 B)
  and v121 INT6 `had2048` head (381,916,160 B), hardlinked across checkpoints.
- **Qwen3-8B pipeline:** V2-L14-ICDF 128-level LUT (0.25 KB) Col256 2.0063 bpw,
  blk4096/blk128 Hadamard + Sinkhorn scaling, P4aB16 BCD, sequential `H_q` replay.
- **Engine:** pure native gfx1201 HIP kernels for all B=1 decode ops in one
  `hipGraphExec_t` (embed/Engram/RMSNorm/HC/GDN/QSA Split-KV/router/MoE/shared/INT6
  head/argmax), dynamic pos/KV, `max_ctx=32768` with FP8 E4M3 KV, chunked layer-major
  prefill and `python -m welq.cli`.

## Repository layout

- `exp_opt/exp_opt1` … `exp_opt/exp_opt129/` — all experiments (`scripts/`, `results/`,
  generated `README.md`); `exp_opt/exp_opt2/fastcore/` shared speed infrastructure.
- `welq/` — production package (`quant/`, `codebooks/`, `kernels/`, `models/`, `eval/`,
  `engine/`, `cli.py`, `server.py`).
- `welq/engine/qwen4_engine.py`, `qwen4_prefill.py`, `qwen4_mtp.py`, `qwen4_verify.py`,
  `qwen4_spec.py`, `welq/server.py` + `welq/kernels/qwen4_decode.hip` — native decode /
  chunked prefill, shared MTP drafter, fused small-M verify + exact rollback, OpenAI server.
- Each experiment's `results/*.jsonl` is the durable record; README tables are generated
  programmatically from them. Checkpoints (`*.pt`), model weights and external work dirs
  are gitignored and rebuilt with per-experiment scripts.
- Exp114–129 were moved from the repo root into `exp_opt/` with script path constants
  updated; a local gitignored `exp_opt118` symlink preserves the targets of unchanged
  protected v118/v121 checkpoint symlinks without editing those assets.

## Evaluation protocol

- **Qwen3-8B:** paired 20×1024-token WT2/C4/LAMBADA windows vs cached BF16 teacher
  (PPL/KLD), downstream LAMBADA/HellaSwag/ARC/Winogrande N=500, live engine parity/speed.
- **Qwen4-35B-A3B:** frozen Mia-11 harness (160 conversations/116,007 official assistant
  tokens, 11 domains) with cached BF16 teacher logprobs; smoke (24 convs, 15,766 tokens)
  and Code+Math Probe (20 convs) for L25 bake-offs; fixed 12GB/16GB Mia byte ceilings.
- **Engine gates:** exact-FP32 reference greedy parity, graph-vs-eager logit max|diff|=0,
  heated `B=1` throughput per context/kv mode, chunk=256 prefill throughput, peak VRAM,
  and 0 private bytes/spills across all compiled HIP functions.

## Phase index

| phase | experiments | summary | details |
| --- | --- | --- | --- |
| Phase 1 | exp1–93 | EXL3/WELQ prototype; WT2/C4/LAMBADA paired eval; Sphere8/Col256 checkpoints v83–v92; locked v95. | `exp_opt/exp_opt95/README.md` |
| Phase 2 | exp94–110 | Native gfx1201 HIP kernels, codebook/kernel bake-offs, Par-v5, zero-decode-cost codebooks; speed/quality gates. | `exp_opt/exp_opt110/README.md` |
| Phase 3 | exp111–113 | Qwen3-8B WELQ-Trellis-Col256 v111–v113, Split-KV attention, INT8 lm_head, sequential H_q build (ALL-GREEN). | `exp_opt/exp_opt113/README.md` |
| Phase 4 | exp114–121 | `welq/` package; Qwen4-35B-A3B streaming/Mia-11 baselines; cal256/cal512/cal_long; 12GB checkpoints v118/v121; packed engine prototype. | `exp_opt/exp_opt121/README.md` |
| Phase 5 | exp122–125 | Native Qwen4 decode engine; 16GB v123; TB_circ multi-BPW codec + WELQ-Engram-v2; full 16GB v125. | `exp_opt/exp_opt125/README.md` |
| Phase 6A–6B | exp126–127 | Engine fusion, chunked prefill, FP8 32K KV, CLI; zero-leakage 4-bucket cal_bal + fairness L25; 16GB v127 ALL-GREEN. | `exp_opt/exp_opt127/README.md` |
| Phase 6C | exp128 | 12GB backport of cal_bal fairness + 32-step TB_circ + WELQ-Engram-v2 -> v128 KL 0.072341 / Top-1 93.612%; engine unchanged; **ALL-GREEN PASS** (Mia v3-12GB disk-skipped). | `exp_opt/exp_opt128/README.md` |
| Phase 7A | exp129 | Engine & serving only: Step0 fixes, shared 452.8 MB MTP drafter (cos ≥0.995 PASS; 0.879 ms/draft honest miss vs 0.85), fused M=2/3/4 verify + 1.02 ms exact rollback, lossless 384/384 v127&v128 K1/2/3, K3 up to 224.9 tok/s, v127+MTP 32K fp8 14.75 GiB, OpenAI SSE server PASS. | `exp_opt/exp_opt129/README.md` |

## Status and honest limitations

- Latest quality gates: exp128 v128 **PASS** (KL target ≤0.0760,
  beats v121 and Mia v2-12GB, domain wins ≥10/11); engine/structural gates
  **PASS**; overall **ALL-GREEN PASS**. Exp129 Phase 7A release gates **PASS**
  (lossless 384/384 v127&v128, speed, VRAM 14.75 GiB, server), with an honest
  **MISS** on the MTP ≤0.85 ms/draft speed target (0.879 ms; shared lm_head bound).
- Mia v3-12GB full eval and live decode remain unmeasured by the explicit Step 0.1
  ≥40 GiB free-disk rule; its metadata ceilings equal Mia v2-12GB.
- Calibration-domain balance is zero-sum (WT2 ↔ C4 ↔ LAMBADA); H_cal SQNR wins do not
  reliably transfer to held-out PPL/KLD, so all decisions use end-to-end paired eval.
- Protected assets unchanged: v113 MD5 `92dadb945c5f714ed405a3332179406d`, v95 MD5
  `d61571d4b6bd044944ffb57624b7d65d`; v127/v128/v125/v121/v118/v123 snapshots unchanged.
  Exp129 modified engine/prefill/decode-kernel sources and added MTP/verify/server files.

## License

AGPL-3.0 — see `LICENSE`.
