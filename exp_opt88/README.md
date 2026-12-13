# exp88 \u2014 welq_sphere_v88: genuinely packed ~2.006 bpw checkpoint BEATING stock EXL3 on WT2

Step 1 gate PASSED -> Step 2 built. ALL tables generated programmatically from
exp_opt88/results/*.jsonl ONLY (scripts/make_tables88.py, delta-consistency asserted).
Prior-experiment reference values are labeled as such and are not exp88 rows.

## Head-to-head paired WT2 (20x1024, 20460 tokens, teacher PPL 10.213)

| checkpoint | PPL | KLD | source |
|---|---:|---:|---|
| **welq_sphere_v88.pt (unpacked from disk)** | **11.727** | **0.2911** | exp88 (this run) |
| Stock EXL3 2.00 bpw | 12.096 | 0.3116 | prior-exp ref (exp_opt1) |
| welq_sphere_v83.pt | 12.788 | 0.3496 | prior-exp ref (exp83) |
| exp55 | 14.293 | 0.6012 | prior-exp ref |
| model_v83 + V1_a v-patch only | 11.990 | 0.3224 | exp88 Step1 |

First genuinely strictly-packed checkpoint (bit_error==0.0 strict pack->unpack,
payload-counted 2.00630 bpw) to beat stock EXL3 on BOTH WT2 PPL and KLD.
Composition: v (V1_a schedule) + gate/up (uniform G4: Sphere8 blk4096 cal256
p=0.75 R0) upgraded; q/k/o/down reused packed from v83 (Sphere4 K17_sub).
Intermediate v+gate / v+up checkpoints skipped per spec (>15s each incl. eval).

Integrity: 252/252 modules unpacked fresh from welq_sphere_v88.pt with integer
re-pack equality (stored payload == re-packed payload) and RMS-vs-quantize-jsonl
deviation <1e-5 for all 144 Sphere4 modules (full-precision rms_full) and <6e-5
for all 108 Sphere8 modules (jsonl rms stored at 4dp; bound = rounding).
Quantize-time bit_error==0.0 recorded per module (quant88/v88_layers/metrics83).
Exact payload: 1,741,909,936 bytes = 2.00630 bpw (file 1,742,139,531 B).

Wall clock (script-internal): safety 684s; v rebuild+3 evals 417s; gate/up
quantize 2956s; pack <60s; assembly unpack+verify+shard-write ~2960s incl. one
ENOSPC recovery (reflink CoW filled disk; reran Sphere8-only write phase);
eval252 430s; Step3 preview 638s; WT2 evals ~40s each.

Tables:

### Step1.1 V_win selection (Sphere8 blk4096 cal256 R0 v-patches into model_v83, WT2 20x1024 paired)

| job | p schedule (L0-3/L4-5/L6-11/L12-23/L24-35) | PPL | KLD |
|---|---|---:|---:|
| V1 | 1.0/1.0/1.0/0.85/0.75 | 12.197 | 0.3288 |
| V1_a | 1.0/1.0/0.85/0.75/0.75 | 11.990 | 0.3224 |
| V1_b | 1.0/0.85/0.85/0.75/0.75 | 12.195 | 0.3451 |

V2/V3/V4 blowup cause (L0-3 means from exp87 jsonl, source-labeled; maxd not recorded in exp87):

| job | L0-3 D_eval | L0-3 D_bulk | L0-3 RMS% | L0-11 D_eval mean |
|---|---:|---:|---:|---:|
| V1 | +0.338 | -0.046 | 32.61 | +0.188 |
| V2 | -0.028 | -0.407 | 30.61 | -0.013 |
| V3 | +0.495 | +0.108 | 32.90 | +0.362 |
| V4 | +0.491 | +0.120 | 32.44 | +0.275 |

### Step1.2 L0-3 gate/up safety (Sphere8 blk4096 cal256 R0; intra-config vs EXL3)

| module | run | D_eval | D_bulk | RMS% | maxd | BCD_s | biterr |
|---|---|---:|---:|---:|---:|---:|---|
| model.layers.0.mlp.gate_proj | G0_v83 | +0.088 | -0.280 | 33.36 | 0.0703 | 0.0 | 0.0 |
| model.layers.0.mlp.gate_proj | S8_p0.75 | +0.541 | +0.185 | 32.98 | 0.0664 | 2.6 | 0.0 |
| model.layers.0.mlp.gate_proj | S8_p1.0 | +0.339 | -0.030 | 33.07 | 0.0543 | 2.39 | 0.0 |
| model.layers.0.mlp.up_proj | G0_v83 | +0.072 | -0.291 | 33.32 | 0.0547 | 0.0 | 0.0 |
| model.layers.0.mlp.up_proj | S8_p0.75 | +0.524 | +0.172 | 32.96 | 0.0636 | 2.4 | 0.0 |
| model.layers.0.mlp.up_proj | S8_p1.0 | +0.321 | -0.044 | 33.05 | 0.0565 | 2.39 | 0.0 |
| model.layers.1.mlp.gate_proj | G0_v83 | +0.811 | +0.161 | 31.22 | 0.0625 | 0.0 | 0.0 |
| model.layers.1.mlp.gate_proj | S8_p0.75 | +1.687 | +1.038 | 32.53 | 0.0598 | 2.41 | 0.0 |
| model.layers.1.mlp.gate_proj | S8_p1.0 | +0.881 | +0.198 | 30.40 | 0.0378 | 2.39 | 0.0 |
| model.layers.1.mlp.up_proj | G0_v83 | -0.539 | -1.049 | 31.00 | 0.0309 | 0.0 | 0.0 |
| model.layers.1.mlp.up_proj | S8_p0.75 | +0.215 | -0.281 | 32.47 | 0.0381 | 2.41 | 0.0 |
| model.layers.1.mlp.up_proj | S8_p1.0 | -0.598 | -1.127 | 30.36 | 0.0275 | 2.39 | 0.0 |
| model.layers.2.mlp.gate_proj | G0_v83 | +1.535 | +0.193 | 31.46 | 0.2239 | 0.0 | 0.0 |
| model.layers.2.mlp.gate_proj | S8_p0.75 | +2.884 | +1.447 | 31.84 | 0.0454 | 2.4 | 0.0 |
| model.layers.2.mlp.gate_proj | S8_p1.0 | +2.168 | +0.694 | 30.07 | 0.0401 | 2.39 | 0.0 |
| model.layers.2.mlp.up_proj | G0_v83 | +0.819 | -0.527 | 31.06 | 0.2374 | 0.0 | 0.0 |
| model.layers.2.mlp.up_proj | S8_p0.75 | +1.883 | +0.480 | 31.81 | 0.0389 | 2.41 | 0.0 |
| model.layers.2.mlp.up_proj | S8_p1.0 | +1.163 | -0.270 | 30.06 | 0.0357 | 2.39 | 0.0 |
| model.layers.3.mlp.gate_proj | G0_v83 | +0.928 | +0.166 | 30.98 | 0.0652 | 0.0 | 0.0 |
| model.layers.3.mlp.gate_proj | S8_p0.75 | +1.688 | +0.857 | 31.67 | 0.0674 | 2.41 | 0.0 |
| model.layers.3.mlp.gate_proj | S8_p1.0 | +1.153 | +0.302 | 30.30 | 0.0419 | 2.39 | 0.0 |
| model.layers.3.mlp.up_proj | G0_v83 | -0.852 | -1.487 | 30.90 | 0.0360 | 0.0 | 0.0 |
| model.layers.3.mlp.up_proj | S8_p0.75 | -0.192 | -0.867 | 31.66 | 0.0462 | 2.41 | 0.0 |
| model.layers.3.mlp.up_proj | S8_p1.0 | -0.723 | -1.422 | 30.27 | 0.0311 | 2.39 | 0.0 |

Step1 gate: V_win=V1_a (11.990/0.3224); G_mode=uniform_p075 (L0-3 gate p0.75-minus-p1.0 D_eval +0.565, D_bulk +0.591); STEP1_PASS=True.

### Step2 packed checkpoint welq_sphere_v88.pt (exact accounting)

- matrix payload bytes: 1,741,897,728; meta bytes: 12,208; total payload: 1,741,909,936
- serialized file bytes: 1,742,139,531; total params: 6,945,767,424
- **effective bpw (payload): 2.00630**; bpw (file): 2.00656 (Sphere4 x144 reused from v83 + Sphere8 x108 new)

### Step2 assembly integrity (252/252)

- modules assembled: 252/252; max RMS deviation vs quantize-time jsonl: 4.94e-05 (assert <1e-5)
- re-pack integer equality (unpacked payload == stored payload): True/252; shape_ok: True/252

### Step2 252-matrix H_eval/H_eval_bulk summary by projection (model_v88 unpacked-from-disk vs EXL3)

| proj | mean D_eval | mean D_bulk | eval wins | bulk wins | mean RMS% | max RMS% | max maxd |
|---|---:|---:|---:|---:|---:|---:|---:|
| q | -0.000 | -0.261 | 18/36 | 0/36 | 32.61 | 32.99 | 0.514 |
| k | +0.119 | -0.162 | 23/36 | 4/36 | 32.67 | 33.03 | 0.113 |
| v | +0.206 | +0.000 | 27/36 | 16/36 | 31.73 | 32.68 | 0.087 |
| o | +0.579 | +0.245 | 25/36 | 21/36 | 32.64 | 32.99 | 0.102 |
| gate | +0.652 | +0.302 | 36/36 | 36/36 | 31.08 | 32.98 | 0.122 |
| up | +0.390 | +0.093 | 35/36 | 32/36 | 30.99 | 32.96 | 0.125 |
| down | +0.334 | +0.129 | 24/36 | 13/36 | 32.50 | 33.48 | 0.395 |

### Step3 uniform-Sphere8 preview (blk4096 cal256 R0; vs EXL3)

| module | run | D_eval | D_bulk | RMS% | maxd | BCD_s | biterr |
|---|---|---:|---:|---:|---:|---:|---|
| model.layers.1.mlp.down_proj | G0_v83 | +3.214 | +3.163 | 33.36 | 0.1016 | 0.0 | 0.0 |
| model.layers.1.mlp.down_proj | S8_p0.75 | +4.504 | +4.431 | 33.50 | 0.0859 | 3.83 | 0.0 |
| model.layers.1.mlp.down_proj | S8_p0.85 | +4.236 | +4.161 | 33.33 | 0.0977 | 3.83 | 0.0 |
| model.layers.1.mlp.down_proj | S8_p1.0 | +3.945 | +3.866 | 33.22 | 0.0938 | 3.81 | 0.0 |
| model.layers.1.self_attn.q_proj | G0_v83 | +0.238 | -0.134 | 32.99 | 0.0803 | 0.0 | 0.0 |
| model.layers.1.self_attn.q_proj | S8_p0.75 | +0.726 | +0.377 | 32.55 | 0.0531 | 1.17 | 0.0 |
| model.layers.1.self_attn.q_proj | S8_p0.85 | +0.637 | +0.275 | 32.58 | 0.0544 | 1.16 | 0.0 |
| model.layers.1.self_attn.q_proj | S8_p1.0 | +0.462 | +0.090 | 32.67 | 0.0473 | 1.37 | 0.0 |
| model.layers.16.self_attn.o_proj | G0_v83 | -0.205 | -0.361 | 32.55 | 0.0532 | 0.0 | 0.0 |
| model.layers.16.self_attn.o_proj | S8_p0.75 | +0.253 | +0.103 | 32.14 | 0.0621 | 1.17 | 0.0 |
| model.layers.16.self_attn.o_proj | S8_p0.85 | +0.202 | +0.038 | 32.22 | 0.0550 | 1.16 | 0.0 |
| model.layers.16.self_attn.o_proj | S8_p1.0 | +0.097 | -0.079 | 32.45 | 0.0634 | 1.16 | 0.0 |
| model.layers.35.mlp.down_proj | G0_v83 | -0.160 | -0.473 | 31.38 | 0.1177 | 0.0 | 0.0 |
| model.layers.35.mlp.down_proj | S8_p0.75 | +0.539 | +0.236 | 32.19 | 0.1074 | 3.82 | 0.0 |
| model.layers.35.mlp.down_proj | S8_p0.85 | +0.429 | +0.116 | 31.57 | 0.1226 | 3.82 | 0.0 |
| model.layers.35.mlp.down_proj | S8_p1.0 | +0.124 | -0.190 | 30.82 | 0.1246 | 3.8 | 0.0 |


## Conclusions
- Step1.1: V1_a (p: L0-5 1.0, L6-11 0.85, L12-35 0.75) = 11.990/0.3224 is V_win.
  V1_b (L4-5 at 0.85) collapses KLD to 0.3451 -> L4-5 p=1.0 is load-bearing.
  V2/V3/V4 blowup (exp87): on L0-3, V2 destroys H metrics too (RMS 30.6% ->
  D_eval -0.028, D_bulk -0.407); V3/V4 have the BEST L0-3 H metrics
  (+0.495/+0.491 D_eval) yet worst WT2 -> H_eval cannot see the L0-11 KLD mode.
- Step1.2: p=0.75 beats p=1.0 on L0-3 gate by +0.565 mean D_eval (no early-gate
  penalty); uniform G4 locked. Gate legs all pass (mean D_eval +1.154 over the
  8 safety matrices, max RMS 33.0%, maxd 0.067, BCD max 2.6s).
- Step2: gate 36/36 and up 35/36 eval wins vs EXL3 in the full 252 summary;
  v 27/36. q/k/o/down unchanged from v83 (means reproduce exp85 audit exactly,
  confirming the fresh-capture pipeline).
- Step3: uniform Sphere8 p=0.75 wins the preview on all 4 families
  (L1q +0.726, L16o +0.253, L1down +4.504, L35down +0.539 D_eval; BCD <=3.83s)
  -> a clean 100% uniform-Sphere8 sweep (exp89) is the obvious next step.

Artifacts: work/welq_sphere_v88.pt (packed checkpoint), work/model_v88/
(unpacked-from-disk eval model), scripts/{capture88,quant_core88,patch88_v,
diag88_safety,gate88,quant88,pack88,assemble88,resume_write88,eval252_88,
step3_88,make_tables88}.py; results/{v88,v88_layers,cause88,safety88,
step1_gate88,quant88,assembly88,eval252_88,step3_88,v88_handles}.jsonl +
bpw88.json + tables88.md.
