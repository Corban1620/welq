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

- `exp_opt1/` — EXL3 harness lineage: pinned vendor checkout (`ba40190…`, not tracked),
  paired WT2 evaluation protocol (20×1024 windows vs cached BF16 teacher logits).
- `exp_opt2/` — CSLQ origins (E8P codebook, shared-rotation/global-target ideas,
  mostly superseded) and **`fastcore/`** shared speed infrastructure.
- `exp_opt3/` … `exp_opt34/` and selected `exp_opt36`–`exp_opt82` — WELQ iteration
  history (Hadamard/LDLQ/BCD evolution, trellis autopsies; each dir has its own
  README with verified tables), split onto archive branches (below) to keep `main`
  focused on the runnable mainline.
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

## Status

Research code, not a production release. No inference kernel is included
(deploying Sphere8 requires a decode kernel in the serving stack, out of scope here).
DOMINANT open problems: per-family calibration mixing for simultaneous
WT2+C4+Lambada KLD wins (exp93 showed the residual is gram-domain, not exponent),
and further encode/capture speedups in `fastcore/`.

## Branches

- `main` — runnable mainline: EXP1 harness, EXP2 origins + `fastcore/`, dependency
  libraries (exp35/41/73–80), and the exp83–93 packed-checkpoint lineage.
- `archive/early-exp03-34` — exp03–34 era (early WELQ iterations).
- `archive/mid-exp36-82` — mid-era experiments not needed by mainline imports
  (exp36, 39–40, 42–50, 52–59, 61–65, 67–70, 72, 74, 81, 82). Dependency dirs
  (37, 38, 41, 45, 51, 60, 66, 71, 73, 75–80 and 18/28/34) stay on `main`.

## License

AGPL-3.0 — see `LICENSE`.
