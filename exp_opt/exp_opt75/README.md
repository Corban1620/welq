# exp_opt75 — Unit-Scale Rotated-Space iter0 + Gauss-Seidel GH-BCD (Stage 1)

Layout (HF [M=out,N=in]): W_hat = diag(dout) Had_out^T diag(su) C[idx] Had_in diag(din/Dc),
idx blocks of 8 along input axis N, su [M] INSIDE Had_out, sv=1.0 exactly.
Payload: idx uint16 [M,N//8] + su fp16 [M] + Dc fp16 [N] + seed42 signs (regenerated)
+ shared 1MB C once. Model-wide extrapolation: 1,742,946,304 B = **2.00749 bpw**
(6,945,767,424 params). Transforms verified exact (roundtrip maxd 2.3e-7, smoke75).

Math verified numerically: R_out^T R_out = I => J(idx) fully row-decoupled with
unit scale s=1 (zero cross-talk by construction); H_rot=T_in H T_in^T,
M_rms=T_in T_in^T (block-diag128), H_reg_rot = H_rot + gamma*mean(diag H_cal)*M_rms
= exact rotated form of H_cal + lam*I. BCD = fastbcd71 structure with s=1,
raw-cstar IVF probe (no renormalization), exact fp32 dJ<0 guard.
**J_reg decreased monotonically on every pass of every Step-1 run (mono_ok
all True; zero explosions)** — the exp74 Jacobi pathology is gone structurally.

## Step 1 mini-ablation (L1 q/gate/down; results/step1_75.jsonl)
Selected config: damp_rel=0.02, schedule B [0.25,0.12,0.06,0.03], refit OFF
(mean evl 29.784; no combo satisfied RMS<=0.335 on all 3, rms_ok=False).
su-refit (in-BCD after passes 2/4, and post-iter0 diagnostic): <=0.015 dB /
+0.05..+0.72 dB respectively — negligible; scales already near-optimal.
Dc guardrail fired on every Step-1 iter0 (Dc path RMS > thresholds) -> Dc=1
fallback used throughout; Dc component effectively inactive in this layout.
Per-pass acceptance: pass0 8-45%, later passes 4-20% (schedule/damp dependent).

| module | iter0 evl by damp .005/.02/.05/.1/.2 (rms @.02) | best BCD evl (combo, rms) | EXL3 evl |
|---|---|---|---|
| L1 q | 26.54/26.64/26.58/26.39/26.06 (.392) | 26.81 (d.05,B; .364) | 27.045 |
| L1 gate | 42.08/41.92/41.50/41.04/40.47 (.343) | 42.57 (d.02,B; .334) | 42.230 |
| L1 down | 18.63/19.14/19.38/19.43/19.32 (.411) | 20.06 (d.1,C; .358) | 17.987 |

BCD sec: q ~1.5s, gate ~3.4s, down ~4.8s (all runs).

## Step 2 — 10-module diagnostic (results/diag75.jsonl; metrics on W_unpacked)
Config: damp 0.02, schedule B, no refit, rms_limit 0.335 checkpoint.

| module | iter0(75) evl (rms) | **W_unpacked evl**/cal (rms,maxd) | parity | iter0_s | BCD_s | exp74 iter0 evl | EXL3 evl |
|---|---|---|---|---|---|---|---|
| L0 q | 24.123 (.393) | **24.286**/25.096 (.390,.208) | 0.0 | 0.1 | 1.70 | 24.232 | 24.833 |
| L0 k | 25.155 (.395) | **25.317**/26.159 (.391,.120) | 0.0 | 0.1 | 0.87 | 25.286 | 25.900 |
| L1 q | 26.637 (.392) | **26.789**/27.221 (.383,.188) | 0.0 | 0.1 | 1.50 | 26.563 | 27.045 |
| L1 k | 26.863 (.393) | **27.028**/27.482 (.384,.150) | 0.0 | 0.1 | 0.86 | 26.814 | 27.284 |
| L1 gate | 41.920 (.343) | **42.562**/42.964 (.334,.049) | 0.0 | 3.6 | 3.49 | 40.723 | 42.230 |
| L2 gate | 42.933 (.337) | **43.577**/43.975 (.330,.175) | 0.0 | 3.6 | 3.50 | 40.594 | 42.199 |
| L3 gate | 38.175 (.338) | **38.614**/39.036 (.330,.056) | 0.0 | 3.6 | 3.50 | 37.196 | 38.132 |
| L1 down | 19.142 (.411) | **19.996**/22.696 (.408,.423) | 0.0 | 4.4 | 4.84 | 16.638 | 17.987 |
| L2 down | 19.859 (.404) | **19.859**/21.366 (.404,.757) | 0.0 | 4.4 | 4.84 | 17.287 | 18.339 |
| L35 down | 22.351 (.347) | **22.394**/23.832 (.337,.197) | 0.0 | 4.4 | 4.82 | 22.964 | 23.480 |

Parity is exactly 0.0 on all modules because every module took the Dc=1
guardrail fallback (Dc fp16 = 1 exact); with an active Dc path parity would be
~1e-4 from Dc fp16 rounding (exp74 measured). Pack structure otherwise exact:
solver su is fp16-quantized before use, signs seed-42 regenerated.

## Stage 1 gate verdict
- Parity <=1e-3 all 10: **PASS** (0.0; see Dc-fallback caveat).
- SQNR beats EXL3 >=8/10 incl named five: **FAIL — 5/10** (L1/L2/L3 gate, L1/L2 down;
  named wins: only L1 down. L0k 25.32<25.90, L1q 26.79<27.05, L1k 27.03<27.28, L35 22.39<23.48).
- RMS <=33.5% all: **FAIL — 3/10** (gates pass .330-.334; attn .383-.395, downs .337-.408).
- BCD_sec <=6.5s gate/down: **PASS** (gates 3.49-3.50s, downs 4.82-4.84s; also <=5.0s target).
=> **No Stage 2.** Progress vs exp74 (0/10 SQNR wins -> 5/10; runtime now passes;
monotonicity exact) but RMS leg is the blocker: unit-scale iter0 RMS inflation
on attn/down (floor-0-style overdamping trade-off reappears as damp_rel:
higher damp lowers RMS but costs SQNR — Step-1 grid shows no damp satisfies
both on q/down). New-layout iter0 alone already beats exp74 iter0 by
+1.0..+2.6 dB on gates/downs.

Artifacts: scripts/{packed75,smoke75,diag75_step1,diag75,debug74*}; results/{step1_75.jsonl,step1_75_selection.json,diag75.jsonl,bpw75.json}; work/packed_*.pt.
