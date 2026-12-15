# Wavefront Entangled Lattice Quantisation (WELQ) for LLMs

Research code for **strictly-packed ~2.006 bpw weight quantization**, prototyped on
Qwen3-8B on a single AMD RX 9070 XT (gfx1201, 16 GB VRAM), pure PyTorch (no custom
CUDA/ROCm kernels). Across 93 experiments the aim has been to prototype and validate
quantizer designs — beating stock EXL3/QTIP at 2.0 bpw on paired WikiText-2 PPL/KLD
was the first milestone, not the final objective. WikiText-2 calibration is not
great general-domain data, but it is a fine, cheap prototyping target; the later
experiments (exp90–93) explicitly test whether the methods generalize off WikiText-2
to C4 and LAMBADA, rather than overfitting to a single benchmark or a single model.

## Headline results (paired 20×1024 windows, 20,460 scored tokens vs BF16 teacher)

| checkpoint | WT2 test | C4 validation | LAMBADA (OOD3) |
|---|---:|---:|---:|
| BF16 teacher | 10.213 / 0.0000 | 15.400 / 0.0000 | 27.457 / 0.0000 |
| Stock EXL3 2.00 bpw | 12.096 / 0.3116 | 18.034 / 0.2254 | 31.361 / 0.2382 |
| welq_sphere_v88 (first packed win) | 11.727 / 0.2911 | — | — |
| **welq_sphere_v89 (WT2 champion)** | **11.448 / 0.2662** | 18.099 / 0.2518 | 31.593 / 0.2823 |
| **welq_sphere_v92 (balanced)** | 12.140 / 0.3121 | **17.362 / 0.2072** | **30.803** / 0.2485 |

v89 (WikiText-calibrated, uniform Sphere8) is the WT2 optimum; v92 (TriMix
calibration: C4-train + FineWeb-Edu + WikiText-2-train) trades WT2 peak for the
best C4 numbers and near-best Lambada. All checkpoints are genuinely packed
(payload-counted **2.00630 bpw**, `bit_error == 0.0` strict pack→unpack) —
dense BF16 imprint results from exp72/73 do **not** count and are documented as such.

## Method (current best pipeline, exp89–92)

- **Codebook:** Sphere8 K32 enumerative E8-lattice packing (2×uint64 per 64 weights,
  exact leader-table coding, 256-entry shared tables) — chosen after a long bake-off
  (E8P, Sphere4 K17_sub, SF_VQ, leader-enumerative variants; see exp77–82).
- **Rotation:** blk4096 Hadamard input rotation + blk128 output rotation, Sinkhorn
  row/col equilibration, per-row fp16 scales fit before the solver.
- **Solver:** block-LDLQ feedback-safe InitB + branchless 240-root GH-BCD with
  fixed RMS checkpointing, post-quant row-scale refit; RMS-capped regimes.
- **Calibration:** strict fp32 Hessians from 262,144 tokens. Domain matters:
  WikiText-2-train → WT2 wins; C4-train → C4 wins; TriMix → balanced (exp90–92).
- **Speed (`fastcore/`, exp94):** vectorized GPU encode/decode + bit-packer
  (bit-identical to reference loops: pack 0.82s, unpack 1.59s, encode 0.62s per
  down-proj payload), bf16-WMMA→fp32-accum capture (rel_Frob ≤3e-4), memoized
  quantize cache (200× on repeats), damp warm-start. Projected full 252-matrix
  sweep ≈ 1200–1400s on RX 9070 XT.

## Key lessons (hard-won)

- H_cal SQNR wins routinely **fail to transfer** to held-out PPL (exp83: 232/252
  H_cal wins yet WT2 loss). Bulk-spectrum (`H_eval_bulk`) and cross-domain audits
  are essential; end-to-end paired PPL/KLD is the only decision metric.
- Calibration domain is a zero-sum dial at this granularity (exp90/91): pure
  single-domain calibration wins its own domain and loses others.
- `exp_opt1`'s dense-imprint BCD gains were **not** 2.01 bpw packable
  (exp74 bit-budget audit) — every checkpoint since exp83 is genuinely packed
  and reload-verified (re-pack integer equality + RMS fidelity, 252/252).

## Repository layout

All experiments live under the single `exp_opt/` container (`exp_opt/exp_opt1/` … `exp_opt/exp_opt94/`, except `exp_opt2/fastcore/` which is the shared infra package); sibling-relative paths (`../exp_optNN/…`) are unchanged by the move. Single `main` branch (archive branches were folded back in).

- `exp_opt1/` — EXL3 harness lineage: pinned vendor checkout (`ba40190…`, not tracked),
  paired WT2 evaluation protocol (20×1024 windows vs cached BF16 teacher logits).
- `exp_opt2/` — CSLQ origins (E8P codebook, shared-rotation/global-target ideas,
  mostly superseded) and **`fastcore/`** shared speed infrastructure.
- `exp_opt/exp_opt3/` … `exp_opt/exp_opt82/` — WELQ iteration history (Hadamard/LDLQ/BCD evolution,
  trellis autopsies; each dir has its own README with verified tables).
- `exp_opt72/` … `exp_opt93/` — mainline: fp32-gram fixes (73), packability audit (74),
  unit-scale solver (75–76), codebook bake-offs (77–82), first packed checkpoint +
  WT2 win (83/88), diagnostics (84–87), v89 uniform Sphere8 (89), OOD audits and
  multi-domain calibration (90–92), Lambada residual forensics (93).
- Per-experiment `results/*.jsonl` are the durable record; every README table is
  generated programmatically from them. Model weights, packed checkpoints (`*.pt`),
  gram caches and eval model copies (`work/`, `models/`) are **gitignored** —
  rebuild them with the per-experiment scripts (each README is the runbook).

## Evaluation protocol

Paired 20×1024-token windows (20,460 scored tokens) against cached BF16 teacher
logits: WikiText-2 test (primary), C4 validation, LAMBADA test (OOD3, strictly
unseen for v92's TriMix calibration). Report PPL + KLD (nats/token) vs teacher.

## Phase 2 — native inference kernels & alternative codebooks (exp94–111)

- **exp94–95:** EXL3 bpw audit (uniform/family — no hidden budget); `welq_sphere_v95.pt`
  locked Phase-1 checkpoint (D_best recipe, 252/252 packed-verified @2.00630bpw;
  WT2 11.803/0.2987, C4 17.248/0.2044, Lambada 30.865/0.2448; zero-shot: trails EXL3
  on Lambada greedy despite PPL wins — margin erosion, exp96).
- **exp97–99 (gfx1201 GEMV):** native HIP Sphere8 decode kernels — parity PASS but
  speed-gated (~40× short: decode dependency chains, not bandwidth; load-only
  streams at 340–448GB/s). ABS_LUT bijection + tree-v3 (zero-division, 61 VGPRs)
  + sparse-split D kernels: best 128.6ms/tok GEMV projection.
- **exp100–102:** WELQ-Prefix8 (E8−¼ sliding-window bijection exact; G_test 10.10dB,
  decode 72µs/down) and Sym8 VQ (G_test 10.48dB; fp16 `v_dot2` kernel 319GB/s down,
  9.0ms/tok) — both trail Sphere8/v95 on real modules (iid/shaping mismatch);
  autopsy: Sym8 loses at iter0 *and* BCD-gain ≈ 0 (tail clipping minor, 2.5–8% MSE).
- **exp103–106:** WELQ-Trellis (G_test 11.46–11.55dB — first codebook to beat
  Sphere8 shaping on Gaussian signal) + Col256 1-column LDLQ/BCD (avg mean3 vs EXL3
  +0.734dB, L1down ≈ v95) + native HIP Viterbi encoder (397ms/matrix vs 11.4s torch).
  Decode kernels remain 140–320GB/s class (emit-throughput / serial-chain bound);
  fused totals 9–16ms/tok vs 7.5ms gate. Accounting locked at exact counts
  (72 gate/up matrices — 252 total, 1741.9MB @2.00630bpw, BF16 24.26ms/tok).
  Open lever: thread-per-group Col256 decode (warp-serial handoff was the flaw)
  paired with Sphere8-class shaping.

## Status

Research code, not a production release. Native gfx1201 decode kernels exist
(exp97–106, parity-verified) but none yet meets the ≤7.5ms/tok speed gate with
v95-class quality. DOMINANT open problems: per-family calibration mixing for simultaneous
WT2+C4+Lambada KLD wins (exp93 showed the residual is gram-domain, not exponent),
a thread-per-group Col256 decode kernel at ≥280GB/s, and further
encode/capture speedups in `fastcore/`.

- **exp107 (Phase 2K)**: accounting locked (gate=72); 1Mul2D −0.58 dB → mul+xor fallback;
  Par-v2 parity PASS, fused 8.8–10.7 ms FAIL; B16 BCD +0.47 dB avg, solve 16.7 s FAIL.
- **exp108 (Phase 2L)**: ALU Irwin-Hall 11.335 dB (0 B LUT) + V4-L15-Hash4D 11.228 dB pass
  G_test; ds_bpermute parity FAILS (cos 0.972), LDS-ring passes but slower than direct load;
  L0-vs-LDS: LDS still faster on GateUp; Hash4D fastest fused 9.80 ms FAIL (>7.5);
  P4aB16 quality ALU +0.606 dB (2/6) FAIL, Hash4D biterr 1.3 FAIL. exp109 not triggered.
- **exp109 (Phase 2M)**: ds_bpermute fixed (ternary predicated-source bug → unconditional-then-select);
  V4-L15-KMeans4D 11.228 dB / 206.7 ms native HIP, V2-L14-2DLUTH-Strat 11.316 dB (ICDF control 11.466,
  both 16 KB codebooks <11.40 target); column-pair `fdot2` single-fp16-x rel 2.08e-4 fail / hi-lo 1e-5 PASS;
  pre-WHT4 4.5 µs; GateUp/Down ≥250 GB/s; best-SK HIP-Graph **6.70 ms/tok = 149.4 tok/s** (KMeans4D) /
  6.96 ms (Strat) → **speed gate PASS**. Full P4aB16 Strat +0.574 dB (2/6), KM4D +0.538 (2/6), bit_error 0.0
  (per-tile BCD acceptance), solve 19.5 s/24.6 s → quality avg/wins gate FAILS; exp110 not triggered.
- **exp110 (Phase 2N)**: zero-decode-cost codebooks — **V2-L16-2DLUT-KM 11.457 dB** (16 KB LUT, native HIP
  1.10 s) hits ≥11.45; V2-L14-ICDF 11.466; V4-L16-KMeans4D 11.349 (0.001 below 11.35, borderline);
  all Par-v5 parity strict PASS (rel ≤7.8e-7), GateUp/Down ≥250 GB/s, heated best-SK HIP-Graph 6.66–7.35 ms/tok
  (150.2–136.1 tok/s) vs BF16 24.26 ms. B_bcd ∈{1,4,8,16} identical, P6==P4a, mult=1.08 +0.11 dB gate.
  Full 6-module locked P4aB16m108: **V2-L14-ICDF +0.860 dB (4/6, solve 16.6 s)**, **V2-L16-2DLUT-KM
  +0.823 dB (4/6, 23.1 s)**, V4-L16-KMeans4D +0.690 (2/6) — bit_error 0.0, RMS ≤33.0% → **both gates
  PASS for V2 codebooks; exp111 unlocked**.
- **exp111 (Phase 3)**: full 252-matrix **WELQ-Trellis-Col256 V2-L14-ICDF** checkpoint
  `work/welq_col256_v111.pt` (payload exact 2.000000 bpw / 1,736,441,856 B; linear payload+scales+256B LUT
  1,741,897,984 B = 2.006284 bpw; file 1,742,163,069 B; 252/252 bit_error 0.0, words repack equal, max RMS
  32.97%, mean RMS 29.36%; solve_sum 1927 s; cached TriMix cal256, zero LAMBADA). 3-domain PPL/KLD:
  WT2 11.857/0.3086, C4 17.406/0.2212, LAMBADA 31.312/0.2708 — **5/6 PPL/KLD wins vs EXL3 and mean PPL
  20.192 < 20.498, but mean KLD 0.26686 > 0.25842 (quality gate FAIL on mean-KLD clause)**; beats v95 on all
  4 downstream tasks (LAMBADA greedy 63.2% vs 61.4%, HellaSwag 57.6 vs 56.6, ARC 52.0 vs 48.8, Wino 59.2 vs
  58.0). Live packed B=1 HIP-Graph engine (6.80 GB VRAM, step-0 logit cos 0.999985/0.999991, maxdiff 0.097/0.084,
  token match 32/32 + 2/32): **ctx=128 10.477 ms/tok = 95.5 tok/s (≥90 gate PASS, ≥100 target missed)**,
  eager 93.0 tok/s; ctx=2048 graph 17.284 ms = 57.9 tok/s; attention 0.592 ms @128. Full detail:
  `exp_opt/exp_opt111/README.md`.

## License

AGPL-3.0 — see `LICENSE`.
