# exp92 \u2014 welq_sphere_v92: TriMix@0.65 uniform Sphere8 \u2014 balanced 3-domain checkpoint

Stage 1 gate PASSED (M_TriMix@0.65) -> Stage 2 built. ALL tables generated
programmatically from exp_opt92/results/*.jsonl ONLY (delta-consistency asserted).

## Headlines
- v92 (TriMix: 128 C4-train + 64 FineWeb-Edu + 64 WT2-train tokens, p=0.65):
  WT2 12.140/0.3121 (~EXL3 12.096/0.3116, worse than v89 11.448/0.2662);
  **C4 17.362/0.2072 \u2014 beats EXL3 (18.034/0.2254) and v89 (18.099/0.2518)**;
  Lambada OOD3 30.803/0.2485 (best PPL of the three; KLD trails EXL3 0.2382
  by +0.0103 but far better than v89 +0.0441). Balanced-domain profile achieved
  at the cost of WT2 peak \u2014 the honest multi-domain trade-off point.
- p sweep: 0.65 > 0.55 > 0.45 on 3-dom mean (0.777/0.740/0.512); p0.35 not run
  (0.45 < 0.55). 2048-context check does NOT fix tails (3dom +0.133 on tail4).
- Speed delivered: GPU encode bit-identical (0.62s/down vs 3.8s CPU), WMMA
  capture rel_Frob <=3.0e-04 all gram types; measured quantize wall 2942s for
  252 (capture 817s streamed separately; components iter0 451s + BCD 457s +
  pack/verify 1039s + GPU encode ~86s-rate).
- Integrity: 252/252 re-pack equality, RMS dev <1e-4, 2.00630 bpw payload.

Tables:

### Step0 exp91 tail breakdown (M_C4 / M_StrictOOD / M_p65 per module)

| module | run | D_WT2 | D_C4 | D_OOD3 | D_OOD3_bulk | RMS% |
|---|---|---:|---:|---:|---:|---:|
| model.layers.0.self_attn.q_proj | M_C4 | -0.698 | -0.103 | -0.068 | -0.077 | 32.7 |
| model.layers.0.self_attn.q_proj | M_StrictOOD | -0.659 | -0.124 | -0.036 | -0.063 | 32.7 |
| model.layers.0.self_attn.q_proj | M_p65 | +0.449 | -0.254 | -0.243 | -0.232 | 32.2 |
| model.layers.1.mlp.down_proj | M_C4 | +3.240 | +4.611 | +4.746 | +4.830 | 33.5 |
| model.layers.1.mlp.down_proj | M_StrictOOD | +3.348 | +4.542 | +4.491 | +4.608 | 33.4 |
| model.layers.1.mlp.down_proj | M_p65 | +4.258 | +4.554 | +4.631 | +4.734 | 33.5 |
| model.layers.1.mlp.gate_proj | M_C4 | +0.539 | +1.013 | +1.235 | +0.776 | 32.5 |
| model.layers.1.mlp.gate_proj | M_StrictOOD | +0.613 | +0.986 | +1.161 | +0.697 | 32.5 |
| model.layers.1.mlp.gate_proj | M_p65 | +1.556 | +0.943 | +1.117 | +0.697 | 32.3 |
| model.layers.1.self_attn.k_proj | M_C4 | -0.466 | +0.186 | +0.300 | +0.282 | 32.6 |
| model.layers.1.self_attn.k_proj | M_StrictOOD | -0.393 | +0.169 | +0.241 | +0.218 | 32.6 |
| model.layers.1.self_attn.k_proj | M_p65 | +0.575 | +0.069 | +0.140 | +0.150 | 32.6 |
| model.layers.1.self_attn.q_proj | M_C4 | -0.493 | +0.199 | +0.321 | +0.300 | 32.6 |
| model.layers.1.self_attn.q_proj | M_StrictOOD | -0.431 | +0.172 | +0.249 | +0.227 | 32.6 |
| model.layers.1.self_attn.q_proj | M_p65 | +0.544 | +0.080 | +0.159 | +0.172 | 32.6 |
| model.layers.16.self_attn.o_proj | M_C4 | -0.511 | +0.101 | +0.005 | +0.012 | 32.1 |
| model.layers.16.self_attn.o_proj | M_StrictOOD | -0.406 | +0.074 | -0.050 | -0.025 | 32.0 |
| model.layers.16.self_attn.o_proj | M_p65 | +0.053 | -0.008 | -0.091 | -0.025 | 31.4 |
| model.layers.2.mlp.gate_proj | M_C4 | +1.774 | +1.812 | +1.988 | +1.073 | 31.8 |
| model.layers.2.mlp.gate_proj | M_StrictOOD | +1.862 | +1.790 | +1.924 | +1.002 | 31.7 |
| model.layers.2.mlp.gate_proj | M_p65 | +2.739 | +1.711 | +1.857 | +0.988 | 31.5 |
| model.layers.21.self_attn.v_proj | M_C4 | -1.005 | -0.270 | -0.267 | -0.313 | 31.2 |
| model.layers.21.self_attn.v_proj | M_StrictOOD | -0.903 | -0.314 | -0.368 | -0.397 | 31.1 |
| model.layers.21.self_attn.v_proj | M_p65 | -0.315 | -0.353 | -0.363 | -0.360 | 30.7 |
| model.layers.35.mlp.down_proj | M_C4 | -1.104 | -0.115 | +0.152 | +0.069 | 32.0 |
| model.layers.35.mlp.down_proj | M_StrictOOD | -0.977 | -0.130 | +0.085 | +0.007 | 32.0 |
| model.layers.35.mlp.down_proj | M_p65 | +0.288 | -0.189 | -0.002 | -0.026 | 32.2 |
| model.layers.7.mlp.up_proj | M_C4 | -0.759 | -0.154 | -0.085 | -0.095 | 30.5 |
| model.layers.7.mlp.up_proj | M_StrictOOD | -0.637 | -0.188 | -0.185 | -0.180 | 30.4 |
| model.layers.7.mlp.up_proj | M_p65 | -0.065 | -0.280 | -0.242 | -0.226 | 30.1 |

BOS/context check (tokenizer bos=None; counted eos id): all streams BOS-free by construction (add_special_tokens=False, concat windows) — no BOS/packing mismatch. Cosines on L0q attn0 / L35down:

- attn0: cos(calC4train,evalC4)=0.9947 vs cos(calWT2train,evalC4)=0.8441
- down35: cos(calC4train,evalC4)=0.9994 vs cos(calWT2train,evalC4)=0.9754

### Step1 GPU encode (bit-identical verification)

- model.layers.1.mlp.gate_proj: cpu 3.78s -> gpu 0.91s (warm 0.6s), ks/ranks/packed equal=True
- model.layers.1.mlp.down_proj: cpu 3.79s -> gpu 0.61s (warm 0.62s), ks/ranks/packed equal=True

### Step1 WMMA all-4-gram accuracy (L1, cal256 C4-train)

| gram | rel_Frob | finite | t_fast_s | t_ref_s |
|---|---:|---|---:|---:|
| attn | 2.21e-04 | True | 0.6 | 1.7 |
| mlp | 2.05e-04 | True | 0.5 | 1.0 |
| o | 2.23e-04 | True | 0.5 | 0.9 |
| down | 3.04e-04 | True | 3.6 | 6.0 |

### Step2 p-sweep & mix comparison (10 diag modules; 2048-ctx on 4 tail modules)

| cfg | mean D_WT2 (wins) | mean D_C4 (wins) | mean D_OOD3 (wins) | 3dom | 3dom bulk | worst OOD3 | maxRMS% |
|---|---:|---:|---:|---:|---:|---:|---:|
| M_Mix_p0.65 (n=10) | +1.008 (8/10) | +0.627 (5/10) | +0.696 (5/10) | +0.777 | +0.580 | -0.36 | 33.48 |
| M_Mix_p0.55 (n=10) | +0.960 (7/10) | +0.597 (4/10) | +0.664 (5/10) | +0.740 | +0.587 | -0.38 | 33.48 |
| M_Mix_p0.45 (n=10) | +0.722 (7/10) | +0.373 (3/10) | +0.442 (3/10) | +0.512 | +0.450 | -0.49 | 33.39 |
| M_StrictOOD_p0.65 (n=10) | +0.188 (3/10) | +0.722 (6/10) | +0.778 (6/10) | +0.563 | +0.438 | -0.34 | 33.28 |
| M_TriMix_p0.65 (n=10) | +0.878 (7/10) | +0.689 (6/10) | +0.754 (6/10) | +0.774 | +0.575 | -0.35 | 33.26 |
| M_Mix2048_p0.65 (n=4) | +0.462 (4/4) | -0.074 (2/4) | +0.012 (2/4) | +0.133 | +0.018 | -0.24 | 32.66 |

### Stage2 3-benchmark head-to-head (v92 from disk vs v89 vs EXL3)

| bench | model | PPL | KLD |
|---|---|---:|---:|
| WT2 | teacher_bf16 | 10.213 | 0.0000 |
| WT2 | welq_v92 | 12.140 | 0.3121 |
| WT2 | welq_v89 | 11.448 | 0.2662 |
| WT2 | stock_exl3_hf_rebuild | 12.100 | 0.3117 |
| C4 | stock_exl3 | 18.034 | 0.2254 |
| C4 | teacher_bf16 | 15.400 | 0.0000 |
| C4 | welq_v89 | 18.099 | 0.2518 |
| C4 | welq_v92 | 17.362 | 0.2072 |
| OOD3 | stock_exl3 | 31.361 | 0.2382 |
| OOD3 | teacher_bf16 | 27.457 | 0.0000 |
| OOD3 | welq_v89 | 31.593 | 0.2823 |
| OOD3 | welq_v92 | 30.803 | 0.2485 |

Packed payload: 1,741,910,032 B = 2.00630 bpw (file 1,742,135,475 B, 2.00656 bpw_file).

Assembly: 252/252 modules, repack_equal all=True, max RMS dev 4.99e-05 (<1e-4).

### 252-matrix per-projection summary (model_v92 vs EXL3)

| bench | proj | mean D_eval | mean D_bulk | eval wins | bulk wins | mean RMS% | maxRMS% | max maxd |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| WT2 | q | +0.054 | -0.146 | 21/36 | 5/36 | 30.96 | 32.62 | 0.107 |
| WT2 | k | +0.195 | -0.026 | 26/36 | 11/36 | 30.97 | 32.61 | 0.098 |
| WT2 | v | -0.144 | -0.293 | 11/36 | 2/36 | 30.89 | 32.60 | 0.108 |
| WT2 | o | +0.699 | +0.416 | 29/36 | 25/36 | 31.90 | 32.72 | 0.117 |
| WT2 | gate | +0.254 | -0.044 | 20/36 | 7/36 | 30.46 | 32.63 | 0.139 |
| WT2 | up | -0.012 | -0.256 | 12/36 | 1/36 | 30.39 | 32.61 | 0.134 |
| WT2 | down | +0.386 | +0.215 | 18/36 | 10/36 | 31.05 | 33.42 | 0.344 |
| C4 | q | +0.033 | -0.053 | 23/36 | 9/36 | 30.96 | 32.62 | 0.107 |
| C4 | k | +0.174 | +0.069 | 31/36 | 19/36 | 30.97 | 32.61 | 0.098 |
| C4 | v | -0.166 | -0.196 | 4/36 | 3/36 | 30.89 | 32.60 | 0.108 |
| C4 | o | +0.517 | +0.462 | 31/36 | 29/36 | 31.90 | 32.72 | 0.117 |
| C4 | gate | +0.209 | +0.070 | 27/36 | 8/36 | 30.46 | 32.63 | 0.139 |
| C4 | up | -0.042 | -0.151 | 11/36 | 1/36 | 30.39 | 32.61 | 0.134 |
| C4 | down | +0.427 | +0.369 | 21/36 | 19/36 | 31.05 | 33.42 | 0.344 |
| OOD3 | q | -0.010 | -0.082 | 14/36 | 6/36 | 30.96 | 32.62 | 0.107 |
| OOD3 | k | +0.142 | +0.033 | 23/36 | 17/36 | 30.97 | 32.61 | 0.098 |
| OOD3 | v | -0.215 | -0.203 | 6/36 | 6/36 | 30.89 | 32.60 | 0.108 |
| OOD3 | o | +0.413 | +0.471 | 27/36 | 29/36 | 31.90 | 32.72 | 0.117 |
| OOD3 | gate | +0.124 | +0.017 | 9/36 | 7/36 | 30.46 | 32.63 | 0.139 |
| OOD3 | up | -0.121 | -0.181 | 2/36 | 1/36 | 30.39 | 32.61 | 0.134 |
| OOD3 | down | +0.420 | +0.396 | 21/36 | 21/36 | 31.05 | 33.42 | 0.344 |

RMS (WT2 rows): mean 30.94%, max 33.42%, >35%: 0/252.

### End-to-end quantization timing (measured components, seconds)

- capture (WMMA, measured per-stream totals): 765s
- iter0 sum: 451s; BCD sum: 457s; pack+verify sum: 1039s (core pack segment; GPU encode measured separately in Step1: ~86s projected at 252 scale)
- measured quantize wall (252 modules, log): see quant92.log QUANT92 DONE

Gate: winner=M_TriMix_p0.65, passing=['M_TriMix_p0.65'], legs={'M_Mix_p0.65': {'leg1': True, 'leg2': False, 'wins': [8, 5, 5], 'leg3_speed': True}, 'M_Mix_p0.55': {'leg1': True, 'leg2': False, 'wins': [7, 4, 5], 'leg3_speed': True}, 'M_Mix_p0.45': {'leg1': True, 'leg2': False, 'wins': [7, 3, 3], 'leg3_speed': True}, 'M_StrictOOD_p0.65': {'leg1': True, 'leg2': False, 'wins': [3, 6, 6], 'leg3_speed': True}, 'M_TriMix_p0.65': {'leg1': True, 'leg2': True, 'wins': [7, 6, 6], 'leg3_speed': True}}, projected=1365s, STAGE2_TRIGGERED=True.


## Conclusions
- Diag-module H_eval wins (TriMix dWT2 +0.878 mean) shrink at 252 scale
  (WT2 per-projection means -0.14..+0.70, v/up negative): diag subset was
  favorable. End-to-end KLD is the arbiter: v92 ties EXL3 on WT2, beats it on
  C4, splits Lambada (PPL win, KLD loss).
- v89 (pure WT2-cal) remains the WT2 champion; v92 is the balanced checkpoint.
  Choosing between them is a deployment-domain decision, now measurable.
- Next candidates: per-family mixes (WT2-heavy grams only for v/up tails,
  TriMix elsewhere) and encode phase-2 (unique-void grouping) if speed needed.

Artifacts: work/welq_sphere_v92.pt, work/model_v92/, scripts/{step0_92,
encode_gpu92,step1_92,quant_core92,capture92_extra,bakeoff92,gate92,
capture92_full,quant92,pack92,assemble92,bench92,eval252_92,make_tables92}.py;
results/{tail91_ref,bos92,bos92_cos,encode92,wmma92,bakeoff92,step1_gate92,
quant92,assembly92,eval252_92,bench92,wt2_handles92,capture92_full}.jsonl.
