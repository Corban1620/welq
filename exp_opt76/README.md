# exp_opt76 — High-Damp iter0 + Sinkhorn (su,sv) + Block-4096 WHT + Fixed RMS-Checkpoint GH-BCD

Stage 1 gate: **FAIL** (parity PASS, RMS PASS 10/10 — first time; SQNR 3/10 FAIL;
runtime FAIL on L35 down 5.93s). No Stage 2. Selected config: damp_rel=0.50,
schedule S1+P5 [0.60,0.30,0.15,0.08,0.08], probes (4,3,2,2), blk128 Had_in +
Sinkhorn (su,sv), Dc OFF (guardrail/new rule), post-BCD su-refit accept-rule.
Exact packed bpw (selected, sv stored, Dc off): **2.00749 bpw** model-wide
(1,742,946,304 B incl shared 1MB C); with Dc stored for all: 2.01055 bpw.

Invariants fixed vs exp75: su/sv fp16-quantized BEFORE solver (parity now
structural, measured 0.0 with Dc=1/off); RMS checkpoint fixed — accept pass iff
rms <= max(0.335, prev_rms), revert only if rms>limit AND rms>prev_rms, then one
local fallback pass at 1.5*gamma. J_reg monotone again on every accepted pass.

Bugs found & fixed during bring-up (honest log): rot_hessian76 diag-order
(left diags must precede Had_in), mrms76 sv placement (outside, not in weights),
Sinkhorn su composition (su_total=su0*su2, not replacement). Butterfly 4096-WHT
verified vs explicit Hadamard (maxd ~1e-5 fp32); context builds 0.02-0.3s.

## Step 1 Ablation A — damp x schedule (M0: blk128, sv=1, Dc=1)
iter0 evl (RMS) by damp .10/.25/.50/1.00; BCD@0.50 S1/S2/S3 evl (rms):
- L0k: 25.17(.355)/24.99(.335)/24.73(.324)/24.36(.315) | 25.29(.335)/25.28(.332)/25.24(.329)
- L1q: 26.39(.349)/25.91(.330)/25.38(.320)/24.74(.313) | 26.56(.333)/26.51(.330)/26.41(.327)
- L1gate: 41.04(.317)/40.28(.310)/39.65(.307)/39.03(.306) | 41.66(.316)/41.51(.314)/41.25(.312)
- L1down: 19.43(.363)/19.25(.343)/18.93(.330)/18.44(.320) | 19.59(.333)/19.75(.335)/19.96(.333)
- L35down: 22.03(.319)/21.58(.311)/21.14(.308)/20.66(.306) | 22.23(.315)/22.17(.313)/22.06(.311)
Best A combo (all-5 RMS<=0.335 eligible): damp 0.50 + S1. Higher damp monotonically
trades SQNR for RMS; BCD@0.5 recovers +0.5..+2.2 dB over iter0 within RMS cap.

## Step 1 Ablation B — modes x Dc at (damp 0.5, S1) [BCD evl/rms; iter0 evl/rms]
Guardrail: Dc fallback iff iter0_rms>0.35 OR (>0.335 AND >1.02*unscaled_rms).
- M1 (128+Sinkhorn): off 25.30/.334, 41.69/.315, 19.64/.332, 26.57/.333, 22.23/.315 (L0k,L1gate,L1down,L1q,L35)
  a25: mostly guard-triggered (identical to off); a15 active only L0k (25.06/.334), L1q (25.68/.335), L35 (22.13/.317) — all <= Dc-off.
- M2 (4096, sv=1): off 25.24, 41.14, 20.26, 26.35, 22.08 — down +0.6 vs M1, gate -0.55.
- M3 (4096+Sinkhorn): off 25.25, 41.14, 20.26, 26.35, 22.08 — ≈M2 (sv adds nothing at 4096).
Dc (a25/a15) never beats Dc-off where active; a25 guard-triggers almost everywhere
(its iter0 RMS > unscaled). Selected B: **M1 + Dc off** (mean evl 27.085, rms_ok).

## Step 1 Ablation C — post-BCD su refit + probe/pass (winner config)
Post-BCD closed-form su refit (fp16, accept iff H_cal improves AND RMS<=0.335):
accepted on all 4 tested modules; d_evl +0.015 (L0k), +0.014 (L1q), +0.179 (L1down),
+0.001 (L35) — small but free. Probe/pass on (L0k,L1q,L1down,L35down) mean evl:
base P4(3,3,3) 23.434 (rms_ok), P5(4,3,2,2) **23.480** (rms_ok, L35 sec 5.9s),
probe(4,3,2) 23.428. Selected P5 (marginal +0.046; costs L35 runtime leg).

## Step 2 — 10-module diagnostic (results/diag76.jsonl; metrics on W_unpacked)
| module | iter0 evl (rms) | W_unpacked evl/cal (rms,maxd) | D vs EXL3 | parity | Dc | iter0_s | BCD_s |
|---|---|---|---|---|---|---|---|
| L0 q | 23.705 (.323) | 24.306/24.998 (.335,.137) | -0.527 | 0.0 | off | 0.3 | 2.03 |
| L0 k | 24.736 (.323) | 25.331/26.059 (.335,.068) | -0.569 | 0.0 | off | 0.1 | 1.23 |
| L1 q | 25.389 (.320) | 26.651/27.003 (.335,.058) | -0.394 | 0.0 | off | 0.1 | 1.84 |
| L1 k | 25.601 (.320) | 26.895/27.268 (.334,.062) | -0.389 | 0.0 | off | 0.1 | 1.22 |
| L1 gate | 39.695 (.307) | 41.858/42.170 (.317,.051) | -0.372 | 0.0 | off | 3.5 | 4.26 |
| L2 gate | 40.964 (.306) | 42.976/43.267 (.315,.140) | +0.777 | 0.0 | off | 3.5 | 4.17 |
| L3 gate | 36.341 (.306) | 38.123/38.444 (.315,.053) | -0.009 | 0.0 | off | 3.5 | 4.17 |
| L1 down | 18.978 (.329) | 19.816/21.691 (.333,.218) | +1.829 | 0.0 | off | 4.4 | 2.15 |
| L2 down | 19.493 (.330) | 20.388/22.025 (.335,.260) | +2.049 | 0.0 | off | 4.4 | 2.16 |
| L35 down | 21.142 (.308) | 22.314/23.424 (.316,.204) | -1.166 | 0.0 | off | 4.4 | 5.93 |

Post-BCD su refit accepted on 8/10 (all but L0k/L1k where fallback pass ran).
Parity exactly 0.0: selected config has Dc off (Dc=1 exact in fp16) and su/sv
pre-quantized — solver sees exact packed scales.

## Gate verdict
- Parity <=1e-3: **PASS 10/10** (0.0).
- SQNR beats EXL3 >=8/10 incl named five: **FAIL 3/10** (wins: L2gate, L1down, L2down;
  named wins: only L1down. Near misses: L3gate -0.009, L1gate -0.372, L1q -0.394, L1k -0.389).
- RMS <=33.5% all: **PASS 10/10** (max .3349) — fixed checkpoint + damp 0.5 works as designed.
- BCD_s <=5.5s every module: **FAIL** (L35down 5.93s with P5; all others <=4.26s).
=> **No Stage 2.** Diagnosis: single global damp trades RMS<->SQNR directly —
exp75 (damp .02) had SQNR wins but RMS fail; exp76 (damp .5) flips both legs.
Step-1 records suggest per-module damp (0.1-0.25 gates/attn for SQNR where RMS
headroom exists, 0.5 downs) could satisfy both legs more often, but that is a
deviation from the single-config gate as specified — future experiment, not run here.

Artifacts: scripts/{packed76,diag76_step1,diag76,smoke76}.py; results/{step1_76.jsonl,step1_76_selection.json,diag76.jsonl,bpw76.json}; work/packed_*.pt.
