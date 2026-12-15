# Wavefront Entangled Lattice Quantisation (WELQ) for LLMs

Research code for **strictly-packed ~2.006 bpw weight quantization**, prototyped on
Qwen3-8B on a single AMD RX 9070 XT (gfx1201, 16 GB VRAM). Across 111 experiments:
**Phase 1 (exp1–96)** built the pure-PyTorch quantization harness and Sphere8/Col256
checkpoints (`v88`, `v89`, `v92`, locked `v95`); **Phase 2 (exp94–110)** moved to
native gfx1201 HIP kernels, codebook bake-offs, and the `Par-v5` warp-coalesced decode
kernel; **Phase 3 (exp111)** built the first full 252-matrix **WELQ-Trellis-Col256
`V2-L14-ICDF`** checkpoint and a live packed `B=1` HIP-Graph Qwen3-8B decode engine.
Beating stock EXL3/QTIP at 2.0 bpw on paired WikiText-2 PPL/KLD was the first
milestone, not the final objective: later experiments explicitly test C4 and LAMBADA
generalization, downstream zero-shot accuracy, and wall-clock throughput rather than
overfitting to one benchmark or one model.

## Headline results (paired 20×1024 windows, 20,460 scored tokens vs BF16 teacher)

| checkpoint | WT2 test (PPL / KLD) | C4 validation (PPL / KLD) | LAMBADA OOD3 (PPL / KLD) |
|---|---:|---:|---:|
| BF16 teacher | 10.213 / 0.0000 | 15.400 / 0.0000 | 27.457 / 0.0000 |
| Stock EXL3 2.00 bpw | 12.100 / 0.3117 | 18.034 / 0.2254 | 31.361 / 0.2382 |
| welq_sphere_v88 (first packed win) | 11.727 / 0.2911 | — | — |
| **welq_sphere_v89 (WT2 champion)** | **11.448 / 0.2662** | 18.099 / 0.2518 | 31.593 / 0.2823 |
| **welq_sphere_v92 (balanced)** | 12.140 / 0.3121 | **17.362 / 0.2072** | **30.803** / 0.2485 |
| **welq_sphere_v95 (locked Phase 1)** | 11.803 / 0.2987 | 17.248 / 0.2044 | 30.865 / 0.2448 |
| **welq_col256_v111 (Phase 3 full 252)** | 11.857 / 0.3086 | 17.406 / 0.2212 | 31.312 / 0.2708 |

- `welq_col256_v111.pt` (V2-L14-ICDF Col256, 252/252 matrices): payload exact
  **2.000000 bpw** (1,736,441,856 B); linear payload + fp16 `(su_eff, sv)` + 256 B shared
  ICDF LUT = 1,741,897,984 B = **2.006284 bpw** (within nominal 2.00630 budget); file
  1,742,163,069 B. Strict reload-from-disk verification: 252/252 shape_ok, `bit_error == 0.0`,
  exact words re-pack equality, max |RMS_decoded − RMS_jsonl| 4.99e-05, **0/252 >33.5% RMS**
  (mean/max RMS 29.36% / 32.97% vs v95 31.16 / 33.42 and EXL3 29.81 / 33.49); solve_sum
  1927 s (cached TriMix cal256, zero LAMBADA).
- v111 vs Stock EXL3: **PPL wins 3/3, KLD wins 2/3 (5/6)**; 3-domain mean PPL 20.192 < 20.498
  but mean KLD 0.26686 > 0.25842 (LAMBADA KLD 0.2708 vs 0.2382) — quality gate fails the
  mean-KLD clause. v111 trails v95 on all three PPL/KLD domains.
- **4-task downstream (N=500)**: v111 beats v95 on **all four** tasks — LAMBADA greedy
  **63.2%** vs 61.4% (+1.8pp, p=0.306; target-position KLD 0.3755 vs 0.3764; teacher top-1
  agreement 78% vs 75%), HellaSwag 57.6% vs 56.6%, ARC-Challenge 52.0% vs 48.8%,
  Winogrande 59.2% vs 58.0%. vs Stock EXL3: LAMBADA −5.0pp (p=0.0046), HellaSwag −0.4pp ns,
  ARC +1.6pp ns, Winogrande +1.2pp ns.
- **Live packed `B=1` HIP-Graph engine (Qwen3-8B, RX 9070 XT)**: loads
  `welq_col256_v111.pt` directly (1.02 s, **6.80 GB peak VRAM** vs BF16 ~16.4 GB); step-0
  logit parity vs HF fp32 `model_v111` cos 0.999985/0.999991, max|diff| 0.097/0.084; token
  match 32/32 and 2/32 across two prompts (second prompt diverges at a near-tie formatting
  token despite passing logit parity). Throughput (heated clocks, 128 full decode steps):
  **ctx=128 HIP-Graph 10.477 ms/tok = 95.5 tok/s** (eager 10.747 ms = 93.0 tok/s;
  ≥90 tok/s gate PASS, ≥100 target not reached); **ctx=2048 17.284 ms/tok = 57.9 tok/s**
  (attention 7.538 ms; ctx=128 attention 0.592 ms). 2.32× locked BF16 24.26 ms/tok.
- All checkpoints are genuinely packed and reload-verified; dense BF16 imprint results
  from exp72/73 do **not** count and are documented as such.

## Method (current Phase 3 pipeline, exp110–111)

- **Codebook (`V2-L14-ICDF`)**: 1,024-state (10-bit overlap) V=2 trellis with `mul+xor`
  hash emit from a **128-level scalar fp16 ICDF LUT (0.25 KB, 256 B)**; 2 bits/weight
  payload on `[256 rows × 1 col]` independent Col256 tiles; 16 KB-LUT trellis variants
  (`V2-L16-2DLUT-KM` 11.457 dB, `V4-L16-KMeans4D` 11.349 dB) were explored in exp110 and
  kept as alternatives. G_test (4096², seed 123): V2-L14-ICDF 11.466 dB.
- **Rotation & scaling**: blk4096 Hadamard input rotation + blk128 output rotation,
  Sinkhorn row/col equilibration, per-row/col fp16 scales (`su_eff`, `sv`), `Dc=1`.
- **Solver**: block-LDLQ feedback-safe `iter0` with exact `Bld=1` Gauss-Seidel column
  LDLQ, then 4-pass `P4a` `[0.45, 0.20, 0.08, 0.03]` batched `B16` GH-BCD with
  per-256-row-tile summed-ΔJ acceptance and full-H pass revert guard, `mult=1.08`,
  post-BCD fp16 `su_eff` refit, `iter0_rms_cap=32.8%`, `rms_limit=max(33.5%, min(34.8%,
  iter0_rms+0.5%))`, exact 2.00630-bpw strict pack verification.
- **Calibration**: cached exp92 **TriMix cal256** fp32 Hessians (128 C4-train + 64
  FineWeb-Edu + 64 WT2-train tokens; **zero LAMBADA**), Hessian balancing `p=0.65`
  globally with an early-attention schedule (`p=1.0` on L0–5 q/k/v/o, `p=0.85` on
  L6–11 q/k/v/o, `p=0.65` elsewhere) confirmed in exp111 Step 0.
- **Decode kernel (`Par-v5` / `welqengine.cu`)**: wave-coalesced `uint4` Col256 tiles;
  register-math trellis decode; 0.25 KB ICDF LUT in L1/global; fixed `ds_bpermute`
  (unconditional compute then select — the ternary form miscompiles on this HIP build);
  fused QKV (3-matrix per-tile `sv`) and GateUp (2-matrix) launches; `pre-WHT4` (4.5 µs)
  fused into `norm_prewht` for RMSNorm+WHT; residual add fused in epilogue; per-layer KV
  caches; warp-parallel GQA decode attention; BF16 `lm_head` (`torch.mm` 1.99 ms).
  Best per-shape split-K: QKV SK16 W4 SF2, O SK16 W8 SF0, GateUp SK16 W4 SF0,
  Down SK32 W8 SF0 (spills 0, priv 0, VGPR 47–66).
- **Speed tooling (`fastcore/`, exp94)**: vectorized GPU encode/decode + bit-packer
  (bit-identical; pack 0.82 s, unpack 1.59 s, encode 0.62 s/down-proj), bf16-WMMA→fp32
  gram capture (rel_Frob ≤3e-4), memoized quantize cache, damp warm-start.

## Key lessons (hard-won)

- H_cal SQNR wins routinely fail to transfer to held-out PPL/KLD; end-to-end paired
  PPL/KLD and downstream accuracy are the only decision metrics.
- Calibration domain is a zero-sum dial (WT2 ↔ C4 ↔ LAMBADA); TriMix@0.65 balances it.
- Prev-lane shuffle intrinsics (`__shfl_up`, `ds_bpermute`) were broken in the odd/even
  ternary/predication forms on this HIP build; unconditional-then-select fixes `ds_bpermute`
  at zero cost. `v_int`/`v_dot2` single-fp16-x loses precision (rel ~2e-4); column-pair
  fdot2 hi/lo split passes (rel ~1e-5) but scalar fp32 remains fastest in Par-v5.
- 1-column Col256 torus tiles + trellis shaping close the 2 dB Gaussian gap vs Sphere8
  (G_test ~11.46 vs ~10.35 dB); on real spiky blocks, per-tile acceptance + full-H guard
  is essential (per-row BCD acceptance corrupts codeword validity, exp109).
- LAMBADA downstream accuracy is margin-erosion limited (lowest target-pos KLD yet worst
  greedy for v95); v111 improves greedy by +1.8pp over v95 but still trails Stock EXL3 by
  5.0pp while winning PPL 3/3 and KLD 2/3.

## Repository layout

All experiments live under `exp_opt/` (`exp_opt/exp_opt1/` … `exp_opt/exp_opt111/`,
plus `exp_opt2/fastcore/` shared infrastructure); single `main` branch.

- `exp_opt1/` — EXL3 harness lineage: pinned vendor checkout (`ba40190…`, not tracked),
  paired WT2 evaluation protocol (20×1024 windows vs cached BF16 teacher logits).
- `exp_opt2/` — CSLQ origins (mostly superseded) and `fastcore/` shared speed package.
- `exp_opt3/` … `exp_opt93/` — WELQ iteration history (Hadamard/LDLQ/BCD evolution,
  packability audit exp74, codebook bake-offs, first packed checkpoints v83/v88,
  WT2 champion v89, OOD audits and TriMix v92, Lambada residual forensics exp93).
- `exp_opt94/` … `exp_opt111/` — Phase 2–3: EXL3 bpw audit & locked v95 (94–96),
  native gfx1201 GEMV kernels and alternative codebooks (97–106), WELQ-Trellis
  Col256, Par-v5 kernel / hip-graph rooflines, and the Phase-3 full checkpoint +
  engine (107–111).
- Per-experiment `results/*.jsonl` are the durable record; every README table is
  generated programmatically from them. Model weights, packed checkpoints (`*.pt`),
  gram caches and eval model copies (`work/`, `models/`) are gitignored — rebuild them
  with the per-experiment scripts (each README is the runbook).

## Evaluation protocol

- **PPL/KLD**: paired 20×1024-token windows (20,460 scored tokens) against cached BF16
  teacher logits on WikiText-2 test, C4 validation, LAMBADA test (strictly unseen OOD3);
  report PPL + KLD (nats/token) vs teacher; 3-domain means and win tally vs Stock EXL3.
- **Downstream (N=500)**: LAMBADA greedy first-token accuracy + target-position
  KL(teacher‖student) + teacher top-1 agreement; HellaSwag and ARC-Challenge `acc_norm`
  (mean per-token log-prob choice scoring); Winogrande accuracy; McNemar exact p.
- **Engine parity**: live packed engine vs HF `AutoModelForCausalLM` (fp32 reference on
  the same bf16 shards) step-0 logits cos ≥0.9999 / max|diff| ≤0.15 and greedy token
  match across 32 tokens on two prompts.
- **Speed gate**: 36-layer 144-fused-launch best-SK HIP-Graph ≤7.5 ms/tok linear
  roofline (Phase 2) and ≥90 tok/s live full-model `B=1` decode at ctx=128 (Phase 3).

## Phase 2 history (exp94–110, condensed)

- **exp94–96**: EXL3 bpw audit (uniform/family — no hidden budget); locked Phase-1
  `welq_sphere_v95.pt` (D_best, 252/252 packed @2.00630 bpw); zero-shot accuracy showed
  v95 trailing EXL3 on LAMBADA greedy despite PPL wins (margin erosion) and was
  best-known WELQ at the time (later v111 beats v95 on all 4 tasks).
- **exp97–102**: native gfx1201 Sphere8 decode kernels (parity PASS but speed-gated,
  load-only 340–448 GB/s); ABS_LUT/tree-v3/sparse-split; Prefix8 and Sym8 VQ codebooks
  trail Sphere8/v95 on real modules (iid/shaping mismatch; Sym8 loses at iter0 and
  BCD-gain ≈0).
- **exp103–106**: WELQ-Trellis (G_test 11.46–11.55 dB, first codebook to beat Sphere8
  shaping) + Col256 1-column LDLQ/BCD (avg mean3 vs EXL3 +0.734 dB, L1down ≈ v95) +
  native HIP Viterbi encoder; accounting locked (252 matrices, 72 gate/up, 1741.9 MB
  @2.00630 bpw, BF16 24.26 ms/tok).
- **exp107–108**: zero-hash/frac `1Mul2D` fallback to mul+xor; ALU Irwin-Hall 11.335 dB;
  `ds_bpermute` parity failure diagnosed; per-tile BCD acceptance required for strict
  re-pack; quality gates fail (+0.47/+0.61 dB avg).
- **exp109–110**: fixed `ds_bpermute`; V4-L15-KMeans4D 11.228 / V2-L14-2DLUTH-Strat
  11.316 / ICDF 11.466 / V2-L16-2DLUT-KM 11.457 dB; column-pair fdot2 hi/lo parity PASS;
  pre-WHT4 4.5 µs; GateUp/Down ≥250 GB/s; heated best-SK HIP-Graph 6.66–7.35 ms/tok
  (150.2–136.1 tok/s) → speed gate PASS. Full 6-module locked `P4a B16 mult1.08`:
  V2-L14-ICDF +0.860 dB (4/6, solve 16.6 s), V2-L16-2DLUT-KM +0.823 dB (4/6, 23.1 s) →
  both gates PASS, exp111 unlocked.

## Phase 3 — full checkpoint & live engine (exp111)

- **Checkpoint `welq_col256_v111.pt`**: 252/252 matrices @2.006284 bpw linear
  (payload exact 2.000000 bpw), strict reload 252/252 `bit_error == 0.0` + exact words
  re-pack, 0/252 >33.5% RMS, kernel parity cos 1.0 / rel 3.8e-7; solve_sum 1927 s.
- **Quality**: 5/6 PPL/KLD wins vs Stock EXL3 (PPL 3/3, KLD 2/3), mean PPL 20.192 <
  20.498, mean KLD 0.26686 > 0.25842 (mean-KLD gate FAIL; LAMBADA KLD is the residual);
  beats v95 on all four downstream tasks (LAMBADA greedy 63.2% vs 61.4%).
- **Engine** (`welq_engine.py` + `welqengine.cu` + `exp_opt111/README.md`): 6.80 GB peak
  VRAM; ctx=128 HIP-Graph **10.477 ms/tok = 95.5 tok/s** (eager 93.0 tok/s; ≥90 gate
  PASS, ≥100 target missed); ctx=2048 graph 17.284 ms = 57.9 tok/s (attention 7.538 ms);
  component split ctx128: linear 7.773, attention 0.592, norms/RoPE/SiLU 0.187,
  BF16 lm_head 1.986, embed 0.005 ms/tok.

## Status

Research code, not a production release. Phase 1 checkpoints (`v89`, `v92`, `v95`) and
the Phase-3 packed Col256 checkpoint `v111` are built and verified (252/252 strict reload
+ packed metadata), and the live packed Qwen3-8B `B=1` HIP-Graph decode engine runs at
95.5 tok/s (ctx=128) in 6.80 GB VRAM. Honest remaining gaps: (1) v111 beats Stock EXL3
on 5/6 PPL/KLD cells and mean PPL but loses LAMBADA KLD / mean KLD and trails v95 on all
three PPL/KLD domains; (2) LAMBADA greedy accuracy still trails Stock EXL3 by 5.0pp
despite passing logit parity; (3) engine ctx=128 is 95.5 tok/s (short of the 100 tok/s
stretch target; attention and lm_head dominate beyond the 7.77 ms linear core), and one
coding-prompt greedy continuation diverged at a near-tie token (2/32 match despite
passing step-0 logit parity); (4) linear core is currently emit/ALU bound at ~230 GB/s
effective on the 0.25 KB ICDF codebook.

## License

AGPL-3.0 — see `LICENSE`.
