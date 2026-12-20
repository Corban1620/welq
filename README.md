# Wavefront Entangled Lattice Quantisation (WELQ) for LLMs

Strictly-packed ~2.0 bpw weight quantization for LLMs on a single AMD RX 9070 XT
(gfx1201, 16 GB VRAM): native gfx1201 HIP decode kernels, multi-BPW Col256 trellis
codecs, and full Qwen3-8B (2.0 bpw) / Qwen4-35B-A3B (12GB and 16GB tiers) packed
checkpoints with a live `B=1` decode engine. Across **138 experiments**, all under
`exp_opt/` (`exp_opt/exp_opt1` … `exp_opt/exp_opt138`).

## Latest result — Phase 10A (exp138, Muse-Glimmer-1.5-30B WELQ 2.5bpw + DFlash-2)

First dense non-Qwen4 model in `welq/models/`: strict Honkware tensor byte ceilings, 32-step `TB_circ`
per-matrix sensitivity allocation, frozen 11-domain BF16-teacher showdown, native gfx1201 engine and
packed 4.0bpw DFlash-2 assistant (tables from `exp_opt/exp_opt138/results/*.jsonl`; protected Qwen4
assets unchanged).

- **Integrity/bytes:** 52/52 layers, 416/416 matrices `bit_error==0.0`, repack 416/416, zero sidecars; text matrices 7876232832 <= 7876765312, lm_head 1009027712 <= 1009360644, embed 2689662976 <= 2689662976; assistant 1547521236 B <= 1.85 GiB.
- **Quality vs Honkware EXL3 2.5bpw:** WELQ KL **0.091895** vs **0.103197**, median KL **0.003482** vs **0.004165**, Top-1 **92.720%** vs **92.568%**, PPL **2.3317** vs **2.2438**; domain KL wins 10/11 -> HONEST MISS: PPL miss (Mean KL/Median KL/Top-1 win).
- **Engine/DFlash gates:** FP32 parity **256/256**, min cos **0.99999756**, graph-vs-eager 0.0; K=0 ctx128/2048 **25.92/23.01 tok/s** (Honkware 46.27/45.74), ctx2K peak **8.631 GiB**; lossless **256/256** x2 modes, MC TV **0.000000**; DFlash emit **18.42 tok/s** peak **10.772 GiB** (honest miss); 64K INT4 **11.885 GiB**; SSE + **840 HIP funcs 0 spills/priv** + pytest **6 fast + 1 GPU pass**.

Prior Phase 9A release (exp137) remains in `exp_opt/exp_opt137/README.md`.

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
  head/argmax), dynamic pos/KV, bf16/fp8/int4 KV with `max_ctx` up to 256K+, chunked
  layer-major prefill, shared BF16 Qwen4 vision tower + mRoPE multimodal prefill, fused native
  sampling, `pyproject.toml`, `welq convert|pull`, zero-pickle safetensors release format and
  `welq serve` (OpenAI image_url, JSON mode, dual-anchor cache, cancellation).

## Repository layout

- `exp_opt/exp_opt1` … `exp_opt/exp_opt138/` — all experiments (`scripts/`, `results/`,
  generated `README.md`); `exp_opt/exp_opt2/fastcore/` shared speed infrastructure.
- `welq/` — production package (`quant/`, `codebooks/`, `kernels/`, `models/`, `eval/`,
  `engine/`, `cli.py`, `server.py`).
- `welq/engine/qwen4_engine.py`, `qwen4_batch.py`, `qwen4_prefill.py`, `qwen4_mtp.py`, `qwen4_verify.py`,
  `qwen4_spec.py`, `suffix_draft.py`, `welq/server.py` + `welq/kernels/qwen4_decode.hip` — native decode /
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
| Phase 7B | exp130 | Serving & real-world MTP: lossless T>0/top_p/top_k sampler, 24-prompt v127/v128 benchmark, PrefixStateCache exact 32/32 + 8K TTFT, 32K fp8 15.2 GiB gate, production OpenAI server SSE/thinking/tools/health/usage. | `exp_opt/exp_opt130/README.md` |
| Phase 7C | exp131 | Engine & packaging: fused native HIP sampler+rejection, native INT4 KV + long-context 64K/128K NIAH, pyproject/`welq` CLI/server smoke. | `exp_opt/exp_opt131/README.md` |
| Phase 8A | exp132 | 128K (v127) / 256K (v128) INT4 KV unlock, per-query sparse prefill, shared BF16 vision tower + multimodal mRoPE/QA, OpenAI `image_url` API/CLI. | `exp_opt/exp_opt132/README.md` |
| Phase 8B | exp133 | Public release: zero-pickle `safetensors` format + `welq convert`/`pull`, dual-anchor prefix cache, SSE cancellation, JSON mode, `--vision-cpu-offload`, image TTFT warmup, fast `pytest`, HF model cards. | `exp_opt/exp_opt133/README.md` |
| Phase 8C | exp134 | Concurrent multi-stream serving: isolated B=2..4 slots, small-M Col256/unique-expert union kernels, 256/256 parity, B=4 up to 321 tok/s, live 4-client SSE 225 tok/s + cancel isolation, pytest 24 pass, 0 spills. | `exp_opt/exp_opt134/README.md` |
| Phase 8D | exp135 | Decode/MTP only: confidence-gated K=1..5 M=2..6 MTP + suffix hybrid, lossless 384/384 & code 256/256, hybrid 168.4/169.0/176.2/174.5 tok/s, code 211-240, 32K fp8 15.09 GiB, B=4 318.5/321.4, 630 HIP 0 spills, pytest 28 pass. | `exp_opt/exp_opt135/README.md` |
| Phase 8E | exp136 | Pure-BF16 chunked prefill: strict parity v127/v128 T128/T2048 chunk256/512, 2K/8K **2334.4/2732.7** and **2394.2/2760.8** tok/s, 8K peak 14.363 GiB, 128K NIAH exact, 706 HIP 0 spills, pytest 32 pass. | `exp_opt/exp_opt136/README.md` |
| Phase 9A | exp137 | Cleanup +83.25 GiB; Engram `auto|ram|nvme` bit-exact max_abs 0; DFlash-2 8-step cos 0.999908, draft 2.90 ms/block; 384/384 x 3 modes x 2 ckpts, MC TV<=0.011; DSpark Overall 164.9/168.2/176.3/171.1 req tok/s (code 267.5-288.0), 32K INT4 14.398 GiB, B4 335.8/339.2, 2K/8K 2341.9/2722.0/2390.6/2763.8, SSE + 788 HIP 0 spills + pytest pass. | `exp_opt/exp_opt137/README.md` |
| Phase 10A | exp138 | **Muse-Glimmer-1.5-30B** 2.5bpw WELQ (52L dense, <= Honkware bytes, 416/416 bit_error 0); vs Honkware KL 0.091895 vs 0.103197 (domain wins 10/11); FP32 parity 256/256; K=0 25.9/23.0 tok/s; DFlash-2 4bpw assistant lossless 256/256 x2, MC TV 0.000000, emit 18.4 tok/s; 64K INT4 11.88 GiB; SSE + 840 HIP 0 spills + pytest pass. | `exp_opt/exp_opt138/README.md` |

## Status and honest limitations

- Latest results: exp138 Phase 10A Muse-Glimmer-1.5-30B 2.5bpw WELQ: 52 layers/416 matrices
  bit_error 0, strict Honkware tensor ceilings, quality vs Honkware KL 0.091895 vs 0.103197 (honest miss: PPL miss (Mean KL/Median KL/Top-1 win)), FP32 parity 256/256, K=0 23.01 tok/s @2K peak 8.631 GiB, DFlash-2 lossless x2 modes + MC TV 0.000000, 64K INT4 11.885 GiB, SSE + 840 HIP 0 spills + pytest pass.
- Mia v3-12GB full eval and live decode remain unmeasured by the explicit Step 0.1
  ≥40 GiB free-disk rule; its metadata ceilings equal Mia v2-12GB.
- Calibration-domain balance is zero-sum (WT2 ↔ C4 ↔ LAMBADA); H_cal SQNR wins do not
  reliably transfer to held-out PPL/KLD, so all decisions use end-to-end paired eval.
- Protected assets (exp138): v127/v128 snapshots byte/mtime identical (47/47 files incl. WELQ-Engram-v2 + INT6 lm_head),
  `mtp_welq.pt` MD5 `3daf20e4f3618781fcfceda39dbce2e9`, `vision_welq.pt` MD5 `23db3f26649d4aed0485fa40c8f5e43e`,
  v95 MD5 `d61571d4b6bd044944ffb57624b7d65d` unchanged; exp138 touched only welq/ models/engine/kernels/new tests + exp_opt138.

## License

AGPL-3.0 — see `LICENSE`.
