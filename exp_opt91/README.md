# exp91 \u2014 multi-domain calibration bake-off: gate FAILS (win-counts + speed), no Stage 2

ALL tables generated programmatically from exp_opt91/results/*.jsonl ONLY.
No v91 checkpoint: Stage 1 gate failed -> Stage 2 not triggered.

## Headlines
- OOD3 locked = EleutherAI/lambada_openai test (20x1024). Baselines: teacher
  27.457 PPL; v89 31.593/0.2823; EXL3 31.361/0.2382 (v89 trails EXL3 on OOD3 too).
- Step1 WMMA capture: rel_Frob 2.1-3.0e-04 (<1e-3), |dSQNR| <=0.0007 dB,
  finite everywhere \u2014 bf16-WMMA + fp32 accumulate is verified safe for down grams.
- Step2: M_Mix (C4+WT2-train) and M_p65 lead on means (3dom +0.753/+0.777,
  WT2 wins 8/10) but C4/OOD3 win counts are 5/10 (<6 required) -> leg2 FAILS.
  M_StrictOOD trails Mix by 0.223 dB 3dom (WT2 wins only 3/10) -> preference
  policy cannot apply. Leg4 speed projection 2061s > 1800s also fails
  (capture 519s measured components + encode 519s dominate).
- Verdict: mixed-domain calibration closes most of the mean gap on all three
  domains simultaneously \u2014 the remaining blocker is per-module win consistency
  (C4/OOD3 tails) plus encode/capture speed. exp92 candidates: per-family
  calibration mixing (WT2-heavy grams for q/k tails), encode vectorization
  phase 2 (perm-rank arrangement cache already; unique-void grouping next).

Tables:

### Step0 exp90 C0 per-module breakdown (source: exp90 bakeoff90.jsonl)

| module | D_WT2 | D_WT2_bulk | D_C4 | D_C4_bulk | RMS% |
|---|---:|---:|---:|---:|---:|
| model.layers.0.self_attn.q_proj | -0.698 | -0.803 | -0.103 | -0.127 | 32.7 |
| model.layers.1.mlp.down_proj | +3.240 | +3.307 | +4.611 | +4.620 | 33.5 |
| model.layers.1.mlp.gate_proj | +0.539 | +0.090 | +1.013 | +0.720 | 32.5 |
| model.layers.1.self_attn.k_proj | -0.466 | -0.511 | +0.186 | +0.155 | 32.6 |
| model.layers.1.self_attn.q_proj | -0.493 | -0.514 | +0.199 | +0.165 | 32.6 |
| model.layers.16.self_attn.o_proj | -0.511 | -0.423 | +0.101 | +0.040 | 32.1 |
| model.layers.2.mlp.gate_proj | +1.774 | +0.534 | +1.812 | +1.060 | 31.8 |
| model.layers.21.self_attn.v_proj | -1.005 | -0.921 | -0.270 | -0.324 | 31.2 |
| model.layers.35.mlp.down_proj | -1.104 | -1.062 | -0.115 | -0.194 | 32.0 |
| model.layers.7.mlp.up_proj | -0.759 | -0.681 | -0.154 | -0.187 | 30.5 |

EXL3 metadata: quantization_config.json records calibration rows=250 cols=2048 (512k tokens); dataset name NOT recorded in checkpoint calibration block = {'rows': 250, 'cols': 2048}.

### Step0 OOD3 baseline (EleutherAI/lambada_openai test, 20x1024 = 20460 tokens)

| model | OOD3 PPL | OOD3 KLD |
|---|---:|---:|
| teacher_bf16 | 27.457 | 0.0000 |
| welq_v89 | 31.593 | 0.2823 |
| stock_exl3 | 31.361 | 0.2382 |

### Step1 bf16-WMMA fp32-accum capture accuracy (cal256 C4-train tokens, down grams)

| module | rel_Frob | finite | |dSQNR| v89 | |dSQNR| exl3 | t_ref_s | t_fast_s |
|---|---:|---|---:|---:|---:|---:|
| model.layers.1.mlp.down_proj | 3.04e-04 | True | 0.0001 | 0.0001 | 13.0 | 7.2 |
| model.layers.35.mlp.down_proj | 2.12e-04 | True | 0.0007 | 0.0002 | 13.0 | 7.2 |

### Step2 3-domain bake-off summaries (10 diag modules; vs EXL3)

| cfg | mean D_WT2 (wins) | mean D_C4 (wins) | mean D_OOD3 (wins) | 3dom mean | 3dom bulk | worst OOD3 | maxRMS% | maxBCD_s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M_C4 | +0.052 (3/10) | +0.728 (6/10) | +0.833 (7/10) | +0.537 | +0.393 | -0.27 | 33.46 | 3.81 |
| M_StrictOOD | +0.142 (3/10) | +0.698 (6/10) | +0.751 (6/10) | +0.530 | +0.384 | -0.37 | 33.36 | 3.81 |
| M_Mix | +0.988 (8/10) | +0.601 (5/10) | +0.669 (5/10) | +0.753 | +0.533 | -0.39 | 33.42 | 3.81 |
| M_p65 | +1.008 (8/10) | +0.627 (5/10) | +0.696 (5/10) | +0.777 | +0.580 | -0.36 | 33.48 | 3.81 |

Fast packer (exp90 measured, source-labeled): pack 2.99s->0.82s, unpack 17.55s->1.59s, encode 7.69s->3.76s per down payload; bit-identical=True.

### Stage 1 gate verdict

- best-effort winner: M_p65 (3dom mean +0.777); passing configs: []
- legs per config: {"M_C4": {"leg1": true, "leg2": false, "leg3": true, "leg4": false, "wins": [3, 6, 7]}, "M_StrictOOD": {"leg1": true, "leg2": false, "leg3": true, "leg4": false, "wins": [3, 6, 6]}, "M_Mix": {"leg1": true, "leg2": false, "leg3": true, "leg4": false, "wins": [8, 5, 5]}, "M_p65": {"leg1": true, "leg2": false, "leg3": true, "leg4": false, "wins": [8, 5, 5]}}
- speed projection: {'capture_s': 519, 'down_fast_total_36L': 259, 'iter0_s': 449, 'bcd_s': 461, 'encode_s': 519, 'pack_s': 113, 'projected_total_s': 2061} (gate <=1800s)
- **STAGE2_TRIGGERED=False**


Artifacts: scripts/{capture91,step0_91,step1_wmma91,quant_core91,bakeoff91,
gate91,make_tables91}.py (+ exp90 fastpack90); results/{c0_ref91,exl3meta91,
ood3_base91,wmma91,bakeoff91,fastpack91,step1_gate91}.jsonl + tables91.md;
work/grams91/{evalOOD3,calC4_128,calFWE_128,calWT2_128}.pt, ood3_windows.pt.
