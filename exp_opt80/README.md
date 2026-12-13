# exp80 — WELQ-Sphere v3: exact K17_sub + branchless Q_E8 + Dc-invariant lam

Stage 1 gate (10 core): **FAIL on SQNR named-module clause + runtime** — parity,
RMS, bpw PASS; SQNR wins **9/10 core** (only L35down loses, -0.779 dB);
BCD_s fails only L35down (6.16s). No Stage 2 per gate discipline.
Selected config: InitB + K17_sub, delta_mult 1.04, BCD P5 [0.50,0.25,0.12,0.06,0.03]
(4 global + 1 local), per-module adaptive damp (smallest with iter0 RMS<=32.8%),
Sinkhorn (su,sv) blk128, Dc off (L35 conditional test below), post su refit rule.
Exact packed bpw: **2.00629** (Dc off; 2.00934 with Dc stored for all).

## Step 0 — forensics (scripts/step0_79.py, step0b_79.py, profile79.py)
G_test ladder (Sphere4): L0 exp78 shrink K16/k9 10.425 -> L1 bisection +0.170 ->
L2 K17 +0.231 -> L3 k17 cap removal +0.015 -> 10.841 packable truth.
Remaining +0.327 vs exp77 11.168 = exp77 counted infeasible groups: its clip
(alpha on original X, 6 iters) left **42.95% of groups at sum k>16** (max 54)
and 3.86% blocks k>9 (Sphere8: 52.4% violate). L4 reproduces exp77 exactly
(11.168/27.643, Delta .8352) with violations measured. Sphere8 K33 needs
130 bits (>2^128) — not packable; K32 max.
BCD profiler (exp78): Q_E8+shrink 71-80% of pass time (879ms gate / 2342ms down
per pass), GEMM+mask 10-16%. Fixed in v80 (below).

## Part 1 — K17_sub exact solver-enforced packing (scripts/sphere80.py)
R17 = 2^64 - cum4[16]; greedy accept of 1140 shell-17 tuples sorted by
(sum k^2, max k, lex): **284 tuples accepted, 79.3% of shell-17 states filled,
zero truncation, zero repair**. ALLOWED_K17_GPU [18,18,18] bool (5.8KB).
G_test verification (bisect with allowed-feasibility): SQNR **10.779 dB**,
RMS 28.911%, Delta* 0.9906, beta* 0.9984, bit_error **0.0**, mass-accepted
78.9% of K17 groups (31.4% of groups are K17 at Delta*). Leader metadata
from exp79: 175 leaders, 1400 B int8 (700 B nibble) + K17 offsets ~3.4KB.

## Part 2 — branchless BCD + h_scale lam fix (scripts/packed80.py)
- Zero .any()/.item()/while syncs in jj loop; v0 precomputed batched per
  superblock (1 Q_E8 call per superblock segment, stale-center approx +
  exact dJ guard at commit); 2 fixed branchless shrink steps (0.98/0.94)
  with Eb fallback; fused fp16 batched GEMM [a0|v0]@R241.T; K17_sub mask
  (tot<=16 | tot==17 & ALLOWED) with exact-norm feasibility recomputation
  (fp16 dot rounding guard); local pass skips c_star/Q_E8 entirely.
- Profile after fix (profile80.py, P4): L1gate BCD 4.21s (was 5.81),
  L1down 3.42s (was 9.72); qe8_shrink 1039->181ms gate, 1991->145ms down.
- h_scale lam: lam = gamma * mean(diag H_rot)/mean(diag M_rms) (== gamma*
  mean(diag H_cal) exactly when Dc=1,sv=1). L35down diagnostic (fixed lam):
  Dc-off h_scale 14.30 evl 22.689/rms.318 sec5.4 | a15 blk128 h2.02 iter0
  22.015/.379 -> BCD 22.321/.358 | a25 blk128 h1.12 20.257/.425 -> 21.226/.402
  | a25 blk4096 h1.10 23.054/.401 -> 23.148/.386 (best evl but RMS fail).
  Dc rejected for L35 by the stated rule (iter0 RMS .38>.325) at every variant;
  Dc-off retained. Dc does not rescue L35 even with corrected lam.

## Part 3.1 — Mini-ablation (scripts/diag80_step1.py)
InitB-K17sub selected (mean evl 27.846, RMS-ok all 5) over InitA1/A2.
Best per module (evl/rms/sec): L0k 25.92/.330/1.1 (P5), L1q 27.19/.330/1.7 (P5),
L1gate 42.95/.312/3.8 (P5), L1down 20.60/.334/4.3 (P4b), L35 22.75/.316/5.4 (P5).
Boundary diagnostic: fraction of groups at sum k=17 after BCD: L0k 28.4%,
L1q 27.7% (Step2 records: .25-.32 across modules) — K17 boundary is heavily used.

## Part 3.2 — Full Stage 1 (14 modules; metrics strictly on W_unpacked)
Core 10 (gate modules): SQNR wins 9/10 — L0q +0.002, L0k +0.026, L1q +0.148,
L1k +0.183, L1gate +0.715, L2gate +1.344, L3gate +0.763, L1down +2.496,
L2down +2.651; only L35down loses (-0.779). RMS <=33.5% on all 10 (max .3344).
Parity 0.0 on all (Dc off; L35 Dc rejected by rule so also 0.0), bit_error 0.0.
Spot-checks (not in gate count): L16o -0.785, L7up -0.232, L16gate -0.120,
L23down -0.183 — all near-miss losses. BCD_s: core <=4.93s except L35down 6.16s;
spots: L23down 6.16s, others <=4.11s. iter0_s 1.1-4.9s.

## Gate verdict (10 core)
- Parity<=1e-3 AND bpw<=2.009: **PASS** (0.0, 2.00629 bpw).
- SQNR >=8/10 incl named five: **FAIL** — 9/10 wins but L35down (named) loses -0.779.
- RMS <=33.5% all: **PASS 10/10**.
- BCD_s <=5.0s every module: **FAIL** — L35down 6.16s (9/10 pass).
=> **No Stage 2** per gate. Remaining blockers are narrow: L35down SQNR+runtime.
Attn modules now all beat EXL3 (closest yet); spots all lose narrowly.

Artifacts: scripts/{sphere80,packed80,bakeoff80,diag80_step1,diag80,profile80}.py;
results/{bakeoff80,step1_80,diag80}.jsonl + selection/bpw/profile json; work/packed_*.pt.
