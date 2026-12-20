# Wavefront Entangled Lattice Quantisation (WELQ) for LLMs

Strictly-packed ~2.0 bpw weight quantization for LLMs on a single AMD RX 9070 XT
(gfx1201, 16 GB VRAM): native gfx1201 HIP decode kernels, multi-BPW Col256 trellis
codecs, and full Qwen3-8B (2.0 bpw) / Qwen4-35B-A3B (12GB and 16GB tiers) packed
checkpoints with a live `B=1` decode engine. Across **139 phases/experiments**, all under
`exp_opt/` (`exp_opt/exp_opt1` … `exp_opt/exp_opt138` plus `exp_opt/exp_opt138b`).

## Latest result — Phase 10B (exp138b, Muse-Glimmer-1.5-30B zero-disk engine optimization)

Engine/kernel-only optimisation of the exp138 2.5bpw WELQ checkpoint (no re-quantisation, downloads or
copies): persistent LDS64 direct-pair dense GEMV, coalesced INT6 lm_head v2, Split-KV GQA decode/MR
attention, fused norms/Hadamard/SiLU, pure-FP16 layer-major chunked prefill and persistent-KV graphed
DFlash-2 draft (tables/cells generated from `exp_opt/exp_opt138b/results/*.jsonl`; exact cell parity asserted).

| metric | before (exp138) | after (exp138b) | target | verdict |
| --- | --- | --- | --- | --- |
| K=0 ctx128/2048 tok/s | 25.92/23.01 | **41.03/39.06** | >=49/47 (Honkware 46.27/45.74) | MISS |
| K=0 ctx8192 tok/s | 21.19 | **37.64** | flat | improved 1.78x |
| dense profile ms / GB/s | 32.75 / 240.1 | **20.18 / 390.3** | - | - |
| INT6 lm_head ms | 2.284 | **1.605** | <=1.85 | PASS |
| attention ctx8K ms | 10.52 | **2.76** | <=1.0 | MISS |
| DFlash draft ms (ctx128/2048) | 56.9/58.9 | **14.8/14.9** | <=5.5 | MISS |
| DFlash effective tok/s (T0/T1, tau) | 18.4 | **65.8/64.9 (3.78/3.66)** | >=150 | MISS |
| DFlash peak VRAM GiB | 10.772 | **11.385** | <=14.5 | PASS |
| prefill 2K/8K tok/s (T155 ms) | seq 23 t/s (19623 ms) | **1285/1068 (633 ms)** | >=1000 | PASS |
| warmed server SSE TTFT ms | 19606 | **356.2** | <=500 | PASS |

- **Exactness gates PASS:** FP32 K=0 parity **256/256** (min cos 0.99999750), MR8 parity 40/40, DFlash
  lossless **256/256 x2 modes**, MC TV 0.0, Qwen4 regression **0.393%/0.335%** (<=1%), warmed SSE PASS,
  **929 HIP funcs 0 private/spills**, pytest **5 fast + 1 GPU + 44 allfast**, protected Qwen4 assets unchanged.
- **Honest misses:** K=0 49/47 and beating Honkware (LDS-gather bound dense + frac/4.0/epilogues);
  attention ctx8K 2.76 ms; MR8 verify body 36.3/51.1 ms; DFlash draft 14.8 ms / 65.8 tok/s.
- Full evidence tables and profile: `exp_opt/exp_opt138b/README.md`. Prior Phase 10A checkpoint/quality
  release (exp138) remains in `exp_opt/exp_opt138/README.md`; Phase 9A in `exp_opt/exp_opt137/README.md`.

Prior 12GB quality release: Phase 6C exp128 v128 (see table below and `exp_opt/exp_opt128/README.md`).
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
- **Expert solver:** block-LDLQ + `P2B16`/`P4aB16` GH-BCD, `blend05`, `mult=1.04`,
  `p=1.0`, `n_prior=2048`; exact BF16 HC/router/norms preserved.
- **Engram / head:** 66 B/row WELQ-Engram-v2 (Had128 + V2 trellis 4-bpW, 10,560,236,544 B)
  and v121 INT6 `had2048` head (381,916,160 B), hardlinked across checkpoints.
- **Qwen3-8B pipeline:** V2-L14-ICDF 128-level LUT (0.25 KB) Col256 2.0063 bpw,
  blk4096/blk128 Hadamard + Sinkhorn scaling, P4aB16 BCD, sequential `H_q` replay.
- **Engine:** pure native gfx1201 HIP kernels for all B=1 decode ops in one `hipGraphExec_t`
  (dynamic pos/KV, bf16/fp8/int4 KV, chunked prefill, shared BF16 Qwen4 vision + mRoPE, fused
  sampler), `pyproject.toml`, `welq convert|pull` safetensors format and `welq serve` (image_url,
  JSON mode, dual-anchor cache, cancellation); Muse-Glimmer dense engine + DFlash-2 (exp138b).

## Repository layout

- `exp_opt/exp_opt1` … `exp_opt/exp_opt138/` plus `exp_opt/exp_opt138b/` — all experiments
  (`scripts/`, `results/`, generated `README.md`); `exp_opt/exp_opt2/fastcore/` shared speed infrastructure.
- `welq/` — production package (`quant/`, `codebooks/`, `kernels/`, `models/`, `eval/`,
  `engine/`, `cli.py`, `server.py`).
- `welq/engine/qwen4_engine.py`, `qwen4_batch.py`, `qwen4_prefill.py`, `qwen4_mtp.py`, `qwen4_verify.py`,
  `qwen4_spec.py`, `suffix_draft.py`, `welq/server.py` + `welq/kernels/qwen4_decode.hip` — native decode /
  chunked prefill, shared MTP drafter, fused small-M verify + exact rollback, OpenAI server.
- Each experiment's `results/*.jsonl` is the durable record; README tables are generated
  programmatically from them. Checkpoints/weights/external work dirs are gitignored and rebuilt
  by per-experiment scripts (exp114–129 moved into `exp_opt/`; `exp_opt118` symlink preserved).

## Evaluation protocol

- **Quality:** paired 20×1024 WT2/C4/LAMBADA (Qwen3-8B) and frozen Mia-11 160 conv / 116,007
  tokens (Qwen4-35B-A3B, exp138 Muse) vs cached BF16 teacher logprobs, fixed byte ceilings.
- **Engine gates:** exact-FP32 parity, graph-vs-eager max|diff|=0, heated lever throughput/VRAM,
  chunked prefill tok/s, warmed SSE TTFT, and 0 private/spills across compiled HIP functions.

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
| Phase 7B | exp130 | Serving & real-world MTP: lossless T>0/top_p/top_k sampler, 24-prompt v127/v128 benchmark, PrefixStateCache exact 32/32 + 8K TTFT, 32K fp8 15.2 GiB gate, production OpenAI server SSE/thinking/tools/health/usage. | `exp_opt/exp_opt130/README.md` |
| Phase 7C | exp131 | Engine & packaging: fused native HIP sampler+rejection, native INT4 KV + long-context 64K/128K NIAH, pyproject/`welq` CLI/server smoke. | `exp_opt/exp_opt131/README.md` |
| Phase 8A | exp132 | 128K (v127) / 256K (v128) INT4 KV unlock, per-query sparse prefill, shared BF16 vision tower + multimodal mRoPE/QA, OpenAI `image_url` API/CLI. | `exp_opt/exp_opt132/README.md` |
| Phase 8B | exp133 | Public release: zero-pickle `safetensors` format + `welq convert`/`pull`, dual-anchor prefix cache, SSE cancellation, JSON mode, `--vision-cpu-offload`, image TTFT warmup, fast `pytest`, HF model cards. | `exp_opt/exp_opt133/README.md` |
| Phase 8C | exp134 | Concurrent multi-stream serving: isolated B=2..4 slots, small-M Col256/unique-expert union kernels, 256/256 parity, B=4 up to 321 tok/s, live 4-client SSE 225 tok/s + cancel isolation, pytest 24 pass, 0 spills. | `exp_opt/exp_opt134/README.md` |
| Phase 8D | exp135 | Decode/MTP only: confidence-gated K=1..5 M=2..6 MTP + suffix hybrid, lossless 384/384 & code 256/256, hybrid 168.4/169.0/176.2/174.5 tok/s, code 211-240, 32K fp8 15.09 GiB, B=4 318.5/321.4, 630 HIP 0 spills, pytest 28 pass. | `exp_opt/exp_opt135/README.md` |
| Phase 8E | exp136 | Pure-BF16 chunked prefill: strict parity v127/v128 T128/T2048 chunk256/512, 2K/8K **2334.4/2732.7** and **2394.2/2760.8** tok/s, 8K peak 14.363 GiB, 128K NIAH exact, 706 HIP 0 spills, pytest 32 pass. | `exp_opt/exp_opt136/README.md` |
| Phase 9A | exp137 | Cleanup +83.25 GiB; Engram `auto|ram|nvme` bit-exact max_abs 0; DFlash-2 8-step cos 0.999908, draft 2.90 ms/block; 384/384 x 3 modes x 2 ckpts, MC TV<=0.011; DSpark Overall 164.9/168.2/176.3/171.1 req tok/s (code 267.5-288.0), 32K INT4 14.398 GiB, B4 335.8/339.2, 2K/8K 2341.9/2722.0/2390.6/2763.8, SSE + 788 HIP 0 spills + pytest pass. | `exp_opt/exp_opt137/README.md` |
| Phase 10A | exp138 | **Muse-Glimmer-1.5-30B** 2.5bpw WELQ (52L dense, <= Honkware bytes, 416/416 bit_error 0); vs Honkware KL 0.091895 vs 0.103197 (domain wins 10/11); FP32 parity 256/256; K=0 25.9/23.0 tok/s; DFlash-2 4bpw assistant lossless 256/256 x2, MC TV 0.000000, emit 18.4 tok/s; 64K INT4 11.88 GiB; SSE + 840 HIP 0 spills + pytest pass. | `exp_opt/exp_opt138/README.md` |
| Phase 10B | exp138b | Muse **zero-disk engine** optimization: K=0 25.9/23.0 -> **41.03/39.06 tok/s** (ctx8K 21.19->37.64), lm_head 1.605 ms, attention 2.76 ms, prefill **1285/1068 tok/s**, warmed TTFT **356 ms**, DFlash draft 14.8 ms / 65.8 tok/s / 11.39 GiB; FP32 256/256, MR parity 40/40, lossless x2 + MC TV 0, Qwen4 <=0.39%, **929 HIP 0 spills**, pytest pass; K=0 49/47, <=1 ms attn, <=5.5 ms draft, >=150 tok/s honest misses. | `exp_opt/exp_opt138b/README.md` |

## Status and honest limitations

- Latest results: exp138b Phase 10B Muse-Glimmer zero-disk engine optimization: K=0 41.03/39.06 tok/s
  (ctx8K 37.64), INT6 lm_head 1.605 ms, Split-KV attention 2.76 ms, prefill 2K/8K 1285/1068 tok/s,
  warmed SSE TTFT 356 ms, DFlash draft 14.8 ms / effective 65.8 tok/s / peak 11.385 GiB; honest misses
  K=0 49/47, attention <=1 ms, draft <=5.5 ms, effective >=150 tok/s. Exactness PASS: FP32 256/256, MR 40/40,
  lossless 256/256 x2 + MC TV 0, Qwen4 regression <=0.39%, 929 HIP 0 spills, pytest; exp138 checkpoint
  quality (KL 0.091895 vs Honkware 0.103197, PPL miss) unchanged in `exp_opt/exp_opt138/README.md`.
- Mia v3-12GB full eval and live decode remain unmeasured by the explicit Step 0.1
  ≥40 GiB free-disk rule; its metadata ceilings equal Mia v2-12GB.
- Calibration-domain balance is zero-sum (WT2 ↔ C4 ↔ LAMBADA); H_cal SQNR wins do not
  reliably transfer to held-out PPL/KLD, so all decisions use end-to-end paired eval.
- Protected assets (exp138/exp138b): v127/v128 snapshots byte/mtime identical (47/47 files incl. WELQ-Engram-v2 + INT6 lm_head),
  `mtp_welq.pt` MD5 `3daf20e4f3618781fcfceda39dbce2e9`, `vision_welq.pt` MD5 `23db3f26649d4aed0485fa40c8f5e43e`,
  v95 MD5 `d61571d4b6bd044944ffb57624b7d65d` unchanged; exp138b touched only welq/ engine/engine kernels/quant/new tests + exp_opt138b.

## License

AGPL-3.0 — see `LICENSE`.
