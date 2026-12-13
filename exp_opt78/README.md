# exp_opt78 — WELQ-Sphere: exact enumerative shell mapping + 240-root GH-BCD

Stage 1 gate: **FAIL** (parity PASS 10/10; SQNR 3/10; RMS 6/10; BCD_s 4/10;
bpw 2.01109 marginal >2.011). No Stage 2. Sphere4 selected over Sphere8.

## Part 1 — Exact bijective shell mapping (scripts/sphere78.py, bakeoff78.py)
E8 table k<=9: 522,001 points, counts [1,240,2160,6720,17520,30240,60480,82560,140400,181680]
(240*sigma_3(k) verified vs enumeration), int8 2*v storage = 4.18 MB (3.98 MiB).
DP tables exact Python ints: sum_{K<=16} C4[K] = cum4[17] has 63 bits (<2^64;
K=17 capacity 1.03e19 tuples also fits); sum_{K<=32} C8[K] < 2^128 verified.
Sphere4: 2-level enumerative pack (pair offsets + quad offsets, uint64 vectorized).
Sphere8: joint enumeration via Python-int 128-bit (hi,lo) pack/unpack.
G_test (seed123) pack->unpack verification, bit error exactly 0.0 both:

| pack | SQNR dB | RMS % | Delta* | beta* | LUT | bpw | verify sec |
|---|---|---|---|---|---|---|---|
| Sphere4 (uint64) | 10.425 | 30.113 | 0.9906 | 1.023 | 4.18MB int8 | 2.000 | 0.8 |
| Sphere8 (2xuint64) | 10.799 | 28.844 | 0.9906 | 1.0053 | 4.18MB int8 | 2.000 | 4.5 |

Honest gap vs exp77 B3a theory (11.168/11.497): the packable format caps each
block at k<=9 (522,001-pt LUT); exp77's shell clip allowed single blocks to
k=16 (norm^2<=32). Per-block cap costs ~0.7 dB. Conway-Sloane Q_E8 verified
exact vs brute force; rank hash exact.

## Part 2 — Solver (scripts/packed78.py)
Layout: exp76 M1 (blk128 Had_out/Had_in + Sinkhorn su/sv, Dc off default),
su_eff = fp16(su*crms*beta*Delta*mult) absorbs beta*Delta (0 extra bits).
iter0: block-8 LDLQ along N with Q_E8 decode + per-block k<=9 shrink +
group sphere projection (cumulative radial shrink, recompute group error
before propagation). Overflow rates: L0k .83->~.5 typical (group-projection
fraction), iter0_s 0.1-16s (Python loops; not <0.5s — reported honestly).
BCD: 240-root algebraic candidates (v0 + R_241, one GEMM scoring, shell-budget
masked k_cand<=k_budget & <=9), exact fp32 dJ guard, super-block lazy-G
(S=32), exp76 fixed RMS checkpoint (accept iff rms<=max(limit,prev_rms);
else single local fallback at 1.5*gamma). J_reg monotone on accepted passes.

Bugs found & fixed: rot_hessian diag order, mrms sv placement, Sinkhorn su
composition, _shrink_to_k must shrink by decoded-point norm (target-norm
version stalls at k=12), group shrink must be cumulative, G/Gm shadowing in
bcd_v78, uint64 overflow via byte-buffer hi/lo construction.

## Part 3.1 — Mini-ablation (5 modules; Sphere4 vs Sphere8)
Selected: **Sphere4, delta_mult 1.05, schedule A [0.40,0.20,0.10,0.05]**
(mean evl 26.562; no combo RMS-ok on all 5). Per-module bests:
| module | Sphere4 best (evl/rms/sec) | Sphere8 best (evl/rms/sec) | damp* (G4 scan RMS .02-.5) |
|---|---|---|---|
| L0k | 25.39/.335/2.9 (m1.05,S1) | 25.53/.330/2.8 (m1.05,S1) | .404/.382/.364/.343/.330 -> .5 |
| L1q | 26.05/.339/3.0 (m1.0,A) | 25.63/.353/4.1 | .459/.422/.395/.362/.342 -> .5 |
| L1gate | 41.76/.329/5.8 (m1.05,A) | 39.87/.334/7.7 | .387/.358/.341/.325/.317 -> .25 |
| L1down | 19.22/.376/9.7 (m1.05,S1) | 18.79/.419/13.3 | .642/.573/.519/.452/.406 -> .5* |
| L35down | 21.05/.329/13.3 (m0.95,A) | 18.58/.333/16.9 | .457/.400/.367/.337/.324 -> .5 |
Sphere8 iter0 is much worse (group-of-8 projection interacts with LDLQ
feedback; iter0 evl 12.0-30.9 vs G4 15.5-36.7) and BCD slower. (*=fallback=largest damp.)
Post-BCD su refit in Step2: accepted 5/10 (+0.001..+0.19 dB cal where accepted).

## Part 3.2 — Full 10-module Stage 1 (win config; metrics on W_unpacked)
| module | damp | Dc | iter0 evl (rms) | W_unpacked evl/cal (rms,maxd) | D vs EXL3 | parity | iter0_s | BCD_s |
|---|---|---|---|---|---|---|---|---|
| L0 q | .5 | off | 23.496 (.330) | 24.227/24.868 (.334,.132) | -0.606 | 0.0 | 4.4 | 3.52 |
| L0 k | .5 | off | 24.594 (.330) | 25.325/26.014 (.335,.059) | -0.575 | 0.0 | 2.9 | 2.92 |
| L1 q | .5 | off | 24.570 (.344) | 26.021/26.313 (.342,.149) | -1.024 | 0.0 | 4.5 | 2.86 |
| L1 k | .5 | off | 24.824 (.344) | 26.295/26.612 (.342,.145) | -0.989 | 0.0 | 3.0 | 2.40 |
| L1 gate | .5 | off | 36.576 (.318) | 41.826/42.178 (.326,.162) | -0.404 | 0.0 | 5.9 | 5.81 |
| L2 gate | .5 | off | 35.184 (.318) | 42.386/42.738 (.328,.155) | +0.187 | 0.0 | 6.1 | 5.85 |
| L3 gate | .5 | off | 33.459 (.318) | 37.737/38.081 (.325,.153) | -0.395 | 0.0 | 5.9 | 5.73 |
| L1 down | .5 | off | 15.451 (.411) | 19.144/21.443 (.392,.331) | +1.157 | 0.0 | 15.7 | 9.72 |
| L2 down | .5 | off | 15.888 (.412) | 19.571/21.503 (.398,.276) | +1.232 | 0.0 | 16.1 | 9.76 |
| L35 down | .5 | **on** | 20.578 (.314) | 21.881/23.305 (.321,1.238) | -1.599 | 4e-4 | 13.5 | 12.31 |

Exact packed bpw (Sphere4, sv on, Dc off): **2.01109 bpw** model-wide
(1,746,073,736 B incl 4.18MB int8 LUT; coding 2.000 + su/sv 16-bit + LUT amortized).
With Dc stored for all: 2.01415 bpw. Pack->unpack lattice bit error 0.0 all modules.
L35down Dc(a15,cap8) accepted by rule (cal 23.48 vs off 23.48+, RMS .320<=.325);
its parity 4e-4 is Dc fp16 rounding. All other modules Dc off (parity exact 0).

## Gate verdict
- Parity <=1e-3: **PASS 10/10** (0.0 except L35 4e-4). Real uint64 pack->unpack.
- SQNR beats EXL3 >=8/10 incl named five: **FAIL 3/10** (L2gate, L1/L2down; named: only L1down).
- RMS <=33.5% all: **FAIL 6/10** (L1q .342, L1k .342, L1down .392, L2down .398 fail).
- BCD_s <=5.0s every module: **FAIL 4/10** (gates 5.7-5.9s, downs 9.7-12.3s).
- bpw <=2.011 strict: **FAIL marginal** (2.01109; Sphere4 LUT 4.18MB vs exp76 C 1MB).
=> **No Stage 2.** Sphere4 packing is exact and BCD monotone/safe, but sphere
constraint + unit-scale iter0 quality (esp. downs iter0 RMS .41 @damp.5) keeps
SQNR/RMS/runtime legs short of EXL3. Sphere8 strictly worse here.

Artifacts: scripts/{sphere78,packed78,bakeoff78,diag78_step1,diag78}.py;
results/{bakeoff78,step1_78,diag78}.jsonl + selection/bpw json; work/packed_*.pt.
