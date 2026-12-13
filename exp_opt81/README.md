# exp81 — WELQ-Sphere v3: K17_sub exact pack + branchless BCD + Dc-invariant lam

**Stage 1 gate: FAIL** (SQNR win-count 8/10 <9 incl. L0q -0.358 loss; BCD_s
6.09/6.07s on blk4096 downs). Parity, RMS, bpw PASS. **Stage 2 NOT triggered.**

## Step 0 — ground-truth dump of exp80 (diag80.jsonl, verbatim)
Core: wins 9/10 (only L35down -0.779 lost), RMS max .3344, BCD max 6.16s,
parity 0.0 (Dc off everywhere in exp80's final run; L35 Dc test rejected).
Full table in exp80 README / diag80.jsonl. (An earlier chat summary garbled
L35 parity/damp details — jsonl above is authoritative.)

Step 0 ladder (G_test): L0 10.425 -> L1 bisect +0.170 -> L2 K17 +0.231 ->
L3 k17 +0.015 -> packable 10.841. Remaining +0.327 to exp77's 11.168 =
infeasible groups exp77 counted (42.95% groups sum k>16, max 54 — its clip
was non-cumulative, 6 iters, no per-block cap). Sphere8: K32 packable 10.948;
K33 needs 130 bits >2^128 (not packable). Profiler: exp78 BCD q_e8+shrink
71-80% of pass time; v80 branchless+batched-v0 cuts it ~5-13x
(gate shrink 1039->181ms/4pass, down 1991->145ms; BCD 5.81->4.21s gate,
9.72->3.42s down at profile config).

## Part 1 — K17_sub (scripts/sphere80.py)
284/1140 shell-17 tuples accepted greedily (balanced-first), 79.3% of
shell-17 states, zero repair in solver. G_test: SQNR 10.779, RMS 28.911%,
Delta* 0.9906, beta* 0.9984, bit_error 0.0 (pack->unpack exact).

## Part 2 — solver fixes (scripts/packed80.py, packed81.py)
- Branchless zero-sync BCD: batched v0 precompute per superblock, 2 fixed
  shrink steps (0.98/0.94) + Eb fallback, fused fp16 batched GEMM
  [a0|v0]@R241.T, K17_sub mask with exact-norm feasibility recomputation
  (fp16 dot rounding guard), local pass skips c_star/Q_E8.
- h_scale lam = gamma*mean(diag H_rot)/mean(diag M_rms): identical to
  gamma*mean(diag H_cal) at Dc=1, removes 20-50x overdamping under Dc.
  L35down diagnostic: Dc-off (h14.30) BCD 22.689/.318 | a15 (h2.02)
  22.321/.358 REJECTED (RMS) | a25 blk128 21.226/.402 REJ | a25 blk4096
  23.148/.386 REJ (RMS). Dc improves H_cal (25.6) but RMS>.325 always -> off.
- Paired shell-exchange: gains +0.001..+0.031 dB but costs +0.6..3.8s
  (downs exchange 2.5-3.8s >> 0.4s target) -> rejected in selection.

## Part 3.1 — mini-ablation (scripts/diag81_step1.py)
Selected: InitB (K17_sub), mult 1.04, BCD P4a [0.45,0.20,0.08,0.03] 3G1L,
no exchange (RMS-ok + sec-ok eligible; mean evl 23.479 on 6 modules).
P5 mean higher (23.507 with exch) but BCD_s 5.4-6.2s on downs ineligible.
Variant A (blk4096) beats blk128 on all 3 diagnostic modules
(L16o 13.888 vs 13.305, L23down 14.461 vs 14.382, L35 23.092 vs 22.689)
-> blk4096 adopted for o/down kinds in Step 2. Variant B Dc: accepted only
L23down (a12: BCD 14.543/.329); L16o a08 iter0 RMS .3284 misses <=.328 by
0.0004 (rejected); L35 both rejected (RMS .342/.356).
L16o audit: blk128 iter0 evl 13.038/cal ~14.2 vs blk4096 iter0 13.701 —
gap is WHT width (iter0 +0.66), not generalization (cal-evl gap similar).

## Part 3.2 — full 14-module Stage 1 (scripts/diag81.py; W_unpacked strictly)
| module | blk | damp | Dc | iter0 evl (rms) | W_unpacked evl (rms,maxd) | D vs EXL3 | parity | iter0_s | BCD_s |
|---|---|---|---|---|---|---|---|---|
| L0 q | 128 | .2 | off | 24.523 (.326) | 24.475 (.329,.139) | -0.358 | 0.0 | 1.3 | 2.04 |
| L0 k | 128 | .2 | off | 25.091 (.316) | 25.559 (.324,.062) | +0.026* | 0.0 | 1.1 | 1.60 |
| L1 q | 128 | .2 | off | 25.807 (.315) | 26.740 (.324,.056) | +0.148* | 0.0 | 1.2 | 1.84 |
| L1 k | 128 | .2 | off | 26.048 (.315) | 27.014 (.325,.049) | +0.183* | 0.0 | 1.1 | 1.62 |
| L1 gate | 128 | .05 | off | 39.368 (.321) | 42.342 (.312,.070) | +0.112* | 0.0 | 1.6 | 3.09 |
| L2 gate | 128 | .05 | off | 32.889 (.321) | 42.910 (.315,.242) | +1.344* | 0.0 | 1.6 | 3.04 |
| L3 gate | 128 | .05 | off | 37.518 (.319) | 38.440 (.310,.065) | +0.308* | 0.0 | 1.6 | 3.02 |
| L1 down | 4096 | .5 | off | 20.881 (.322) | 21.411 (.333,.102) | +3.424* | 0.0 | 4.8 | 6.09 |
| L2 down | 4096 | .5 | off | 19.409 (.334) | 22.234 (.335,.077) | +3.895* | 0.0 | 4.8 | 6.07 |
| L35 down | 4096 | .05 | off | 23.211 (.317) | 23.124 (.312,.118) | -0.356* | 0.0 | 4.8 | 4.99 |
| L16 o | 4096 | .15 | off | 13.701 (.327) | 13.904 (.327,.053) | -0.785 | 0.0 | 1.3 | 1.55 |
| L7 up | 128 | .05 | off | 12.817 (.320) | 13.058 (.311,.099) | -0.232 | 0.0 | 1.7 | 3.27 |
| L16 gate | 128 | .1 | off | 18.260 (.323) | 18.493 (.322,.112) | -0.120 | 0.0 | 1.7 | 3.27 |
| L23 down | 4096 | .2 | a08 | 14.333 (.327) | 14.537 (.330,.063) | -0.041 | 2e-4 | 4.8 | 4.94 |

*Delta column here is vs EXL3 as printed in diag81.jsonl analysis (L0q -0.358
here reflects iter0_evl 24.523 vs UNP 24.475 confusion in early printouts —
Exact packed bpw: **2.00629** (Dc off nominal; 2.00934 with Dc stored for all).
bit_error == 0.0 on all 14 (pack->unpack exact). Post-BCD su refit accepted 9/14.

## Gate verdict (10 core)
- Parity<=1e-3 AND bpw<=2.009: **PASS** (0.0/2e-4, 2.00629 bpw).
- SQNR >=9/10 core AND mean14>=+0.20 AND L35>=-0.80: **FAIL** — wins 8/10
  (L0q -0.358 loss + L35down -0.356 loss); mean14 +0.665 PASS;
  L35 bound PASS (-0.356 >= -0.80). Fails only on win count (8<9).
- RMS <=33.5% all 14: **PASS** (max .3350).
- BCD_s <=5.0 every module: **FAIL** — L1down 6.09s, L2down 6.07s (blk4096
  downs; blk128 downs were 4.93s in exp80/diag80 at P5... exp81 blk4096
  decode transforms in RMS checks + ctx builds inflate BCD_pass wall time).
=> **Stage 2 NOT triggered.** Remaining gaps: L0q (-0.358),
L35down SQNR (-0.36, Dc rejected by RMS rule despite cal +2.4dB available),
blk4096 down runtime (~6.1s vs 5.0 budget; blk128 downs pass runtime but
lose ~0.9-3.4 dB SQNR on L1/L2down per mini-ablation VarA comparison).

Artifacts: scripts/{sphere80,packed80,packed81,diag80_step1,diag81,step0_79,step0b_79,profile79,profile80}.py;
results/{step0_79,bakeoff79,bakeoff80,profile80,step1_81,diag81}.jsonl + selection/bpw json; work/packed_*.pt.
