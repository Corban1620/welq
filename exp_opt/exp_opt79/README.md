# exp79 — WELQ-Sphere v2: leader-enumerative Sphere4 + feedback-safe iter0 + fast 240-root BCD

Stage 1 gate: **FAIL** (parity PASS, RMS PASS 10/10, bpw PASS; SQNR 5/10, runtime 9/10).
Closest simultaneous pass so far across exp75-78. No Stage 2.

## Step 0 — Forensic ladder (G_test seed123, Sphere4 unless noted)
| rung | config | SQNR | RMS% | Delta* | beta* |
|---|---|---|---|---|---|
| L0 | exp78 shrink, K16 k9 | 10.425 | 30.113 | 0.9906 | 1.0233 |
| L1 | 8-step bisection, K16 k9 | 10.595 | 29.529 | 0.9906 | 1.0119 |
| L2 | bisection, K17 k9 | 10.826 | 28.753 | 0.9906 | 0.9952 |
| L3 | bisection, K17 k17 | 10.841 | 28.706 | 0.9906 | 0.9944 |
| S0 | Sphere8 exp78 shrink K32 k9 | 10.799 | 28.844 | 0.9906 | 1.0053 |
| S1 | Sphere8 bisection K32 k9 | 10.900 | 28.509 | 0.9906 | 0.998 |
| S2 | Sphere8 bisection K32 k32 | 10.948 | 28.353 | 0.9906 | 0.9951 |
| S3 | Sphere8 bisection K33 k33 | 11.069 | 27.961 | 0.9906 | 0.9858 |
| L4 | exp77 exact B3a procedure | 11.168 | 27.643 | 0.8352 | 1.0789 |

Gap decomposition (Sphere4, exp78 10.425 -> exp77 11.168 = 0.743 dB):
shrink->bisection +0.170, K16->17 +0.231, per-block cap removal +0.015,
remaining +0.327 = **exp77 counted infeasible groups**: its clip (alpha on
original X, 6 iters, no per-block cap) left **42.95% of groups at sum k>16**
(max 54) and 3.86% of blocks at k>9 (Sphere8: 52.4% groups violate). L4
reproduces exp77 exactly (11.168/27.643, Delta .8352) with those violations
measured. Packable truth: L3 10.841. Sphere8 K33 needs 130 bits (>2^128,
cum8[34] bitlen 130) — not packable in 2xuint64; K32 it is.
Sphere8-Sphere4 at L3-equivalent rung: 10.948-10.841=+0.107 <+0.25 -> Sphere8
solver test not triggered (per spec).

BCD profiler (exp78 240-root, 1 pass, CUDA events): L1gate 1239ms/pass,
L1down 2917ms/pass (x4 ~= measured 5.8-11.7s range). Breakdown:
Q_E8+shrink 71-80%, 241-GEMM+mask 10-16%, dJ guard 5-8%, c_star 1.5-3%,
Gtile/flush ~3%. Bottleneck = repeated q_e8 calls in _shrink_to_k loops
(up to 12+3/pass-block) + syncs. Fixes in v79: lean q_e8 (no sync/clone,
verified bit-identical), <=2 Q_E8 evals/block in BCD, fused batched fp16
GEMM for [a0|v0]@R241.T, local pass skips c_star/Q_E8 entirely.

## Step 1 — Leader-enumerative coding (scripts/sphere79.py)
175 leaders total (all shells k<=17), orbit sums verified == 240*sigma_3(k)
EXACTLY for every k=1..17 (asserted in code). Metadata: 1400 B int8
(700 B nibble-packed) — <<64KB. Sign coding: int class 2^nz patterns (sum
parity invariant); half class per-leader valid masks (sum s_i*b_i = 0 mod 4;
128 patterns/leader — NOT uniform even-popcount: that bug was found & fixed).
Permutation rank/unrank verified exhaustive on test multisets + orbit tests.
Pack verification on G_test: Sphere4 K17 10.773 dB bit-error 0.0 (79.3% of
shell-17 tuples representable; capacity repair shrinks overflow groups),
Sphere8 K32 10.948 dB bit-error 0.0. Model-wide bpw (selected Sphere4 K16,
su+sv, Dc off): **2.00629 bpw** (2.00934 with Dc stored for all).

## Step 2 — Mini-ablation (5 modules; scripts/diag79_step1.py)
Init B (group-consistent 8x8 LDLQ + bisection redo) beats Init A (block-32 +
polish): selected B/mult1.05/P4 (mean evl 27.796, RMS-ok all 5).
Init B iter0 vs exp78 iter0: L1q 26.61 vs 24.57 (+2.04 dB), L1gate 40.78,
L1down 19.55, L35 22.15 — feedback-safe redesign eliminates the -3.1..-5.8 dB
iter0 collapse. A1/A2 within 0.15 dB of B. BCD P4 vs P3: +0.03 mean.
**K17 capacity repair measured catastrophic on real layers** (L1gate BCD
42.66 -> 33.41 after Euclidean repair; H-weighted repair 34.63): BCD drives
groups to shell-17 high-rank tuples whose repair distortion is H-expensive.
Step 2 therefore uses **Kmax=16** (full shell fits uint64, no repair):
L1gate BCD 42.34 (only -0.32 vs K17 pre-repair) with exact packability.

## Step 3 — Full 10-module Stage 1 (winning config InitB/m1.05/P4, K16)
| module | damp | Dc | iter0 evl (rms) | W_unpacked evl/cal (rms,maxd) | D vs EXL3 | parity | iter0_s | BCD_s |
|---|---|---|---|---|---|---|---|---|
| L0 q | .5 | off | 23.977 (.316) | 24.475/25.110 (.323,.156) | -0.358 | 0.0 | 1.2 | 2.04 |
| L0 k | .5 | off | 25.091 (.316) | 25.559/26.235 (.324,.062) | -0.341 | 0.0 | 1.1 | 1.60 |
| L1 q | .5 | off | 25.807 (.315) | 26.740/27.062 (.324,.056) | -0.305 | 0.0 | 1.2 | 1.84 |
| L1 k | .5 | off | 26.048 (.315) | 27.014/27.362 (.325,.049) | -0.270 | 0.0 | 1.1 | 1.62 |
| L1 gate | .05 | off | 39.368 (.321) | 42.342/42.657 (.312,.070) | +0.112 | 0.0 | 1.6 | 3.09 |
| L2 gate | .05 | off | 32.889 (.321) | 42.910/43.233 (.315,.242) | +0.711 | 0.0 | 1.6 | 3.04 |
| L3 gate | .05 | off | 37.518 (.319) | 38.440/38.766 (.310,.074) | +0.308 | 0.0 | 1.6 | 3.02 |
| L1 down | .5 | off | 19.022 (.333) | 19.824/21.772 (.334,.172) | +1.837 | 0.0 | 4.6 | 4.16 |
| L2 down | .5 | off | 19.409 (.334) | 20.256/21.827 (.333,.280) | +1.917 | 0.0 | 4.6 | 2.55 |
| L35 down | .1 | **on** | 21.916 (.316) | 22.014/23.374 (.312,1.266) | -1.466 | 4e-4 | 4.6 | 5.85 |

Bit error 0.0 on all modules (real pack->unpack via leader coder + uint64).
Post-BCD su refit accepted 6/10. L35down Dc(a15) accepted by rule (parity 4e-4).

## Gate verdict
- Parity <=1e-3 AND bpw<=2.009: **PASS 10/10** (2.00629 bpw, bit-error 0.0).
- SQNR beats EXL3 >=8/10 incl named five: **FAIL 5/10** (wins: 3 gates + L1/L2 down;
  named wins: only L1down. Attn near-misses -0.27..-0.36 dB; L35 -1.47).
- RMS <=33.5% all: **PASS 10/10** (max .3344).
- BCD_s <=5.0s every module: **FAIL 9/10** (L35down 5.85s with Dc ctx).
=> **No Stage 2.** Attn gap is now small (-0.27..-0.36 dB) and systematic;
L35down remains the outlier (iter0 21.9 vs EXL3 23.48).

Artifacts: scripts/{step0_79,step0b_79,profile79,sphere79,packed79,diag79_step1,diag79}.py;
results/{step0_79,step1_79,diag79}.jsonl + selection/bpw json; work/packed_*.pt.
