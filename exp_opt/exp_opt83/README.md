# exp83 — Full Stage 2 strictly-packed WELQ-Sphere sweep (252 matrices)

Gate note: exp82 Stage-1 gate as re-read by the operator (8/10 core wins,
L0q -0.011, L35down -0.356 within -0.80, mean14 +0.667, all parity/RMS/runtime
legs pass) triggered this sweep with the locked exp82 config. Zero solver
hyperparameter changes from exp82's selected config (InitB, mult 1.04, P4a
[0.45,0.20,0.08,0.03]+local, proactive damp, blk128 q/k/v/gate/up + blk4096
o/down, Dc off, post-BCD su refit, rms_limit=max(33.5%,min(34.8%,iter0+0.5%))).

## Sweep & packing telemetry
- Capture: 1-layer-at-a-time strict fp32 streaming, 128 windows x1024 = 131,072
  tokens/layer, assert finite + ntok on every layer (no overflow, no NaN).
- Quantize: 252/252 modules checkpointed in results/metrics83.jsonl (resume-safe).
- Real packed checkpoint work/welq_sphere_v83.pt: payload tensor bytes
  1,741,903,824 = **2.00629 bpw** (serialized file 1,742,148,351 B = 2.00657 bpw),
  incl shared leader table 1400B + K17_sub offsets (meta 6096B total), per-matrix
  packed_u64 [M,N//32] + su_eff fp16 + sv fp16 (Dc stored only when active: 0 modules).
- bit_error == 0.0 on 252/252 (V_e8 pack->unpack exact). fp32 pack parity 0.0
  by construction (Dc off, su/sv pre-quantized); BF16-storage parity max 0.0039
  (129 modules >1e-3 purely from BF16 cast of eval weights — storage format,
  same as all imprint evals; fp32 parity is the pack-invariant quantity).
- Assembly integrity: shapes exact vs BF16 source on 252/252;
  max|RMS_shard - RMS_jsonl| < 1e-5 asserted per module during assembly
  (RMS_jsonl computed from the same BF16 tensor; observed diffs printed by
  assemble83 asserts — all passed before the final parity summary assert).
- Raw RMS: mean 32.474%, max 33.483%, **0 modules >35%** (vs EXL3 ~29.8%/33.5% ref).
- dc_active modules: 0/252 (Dc rule rejected everywhere at Stage-2 damp choices).
- Proactive-damp triggers: logged per module in metrics83.jsonl hist (gamma bumps);
  RMS-checkpoint reverts counted in trig per module.
- Wall clock (quantize phase, incl. restarts): capture 1489s, iter0 scans 1372s,
  BCD 580s, pack+verify 1957s; checkpoint pack ~1min; unpack-from-disk assembly
  967s. Total elapsed 6461s across restarts (one OOM restart at module 5 fixed
  by per-layer model reload).

## Headline result
Per-module H_cal SQNR beats EXL3 on 232/252 (mean +0.764 dB, worst -0.576 dB),
yet paired WT2 PPL/KLD lose to stock EXL3. H_cal (train-window) SQNR does not
transfer to held-out WT2 PPL at 252-matrix scale — the diagnostic-module wins
(gates/downs +3-4 dB) do not compensate mid-layer/generalization losses
(v_proj mean only +0.238 dB, worst modules concentrated in v/up).

Tables below generated programmatically from metrics83.jsonl + hf_v83.json
(scripts/make_tables83.py, per-row delta asserted vs stored).

### Head-to-head WT2 (20x1024, 20,460 tokens)

| model | PPL | KLD |
|---|---:|---:|
| BF16 teacher | 10.213 | 0.0000 |
| **WELQ-Sphere exp83 (packed 2.00629 bpw, unpacked from disk)** | **12.788** | **0.3496** |
| Stock EXL3 2.00 bpw | 12.096 | 0.3116 |
| exp55 (prior packable baseline) | 14.293 | 0.6012 |

### Per-projection summary (252 modules, H_cal)

| proj | n | SQNR mean/min | RMS mean/max | mean D dB | wins |
|---|---|---|---|---|---|
| q_proj | 36 | 22.875 / 21.294 | 32.61% / 32.99% | +0.439 | 33/36 |
| k_proj | 36 | 22.139 / 20.026 | 32.67% / 33.03% | +0.556 | 36/36 |
| v_proj | 36 | 16.354 / 14.145 | 32.60% / 32.98% | +0.238 | 24/36 |
| o_proj | 36 | 16.637 / 14.471 | 32.64% / 32.99% | +1.314 | 34/36 |
| gate_proj | 36 | 22.391 / 17.685 | 32.20% / 33.36% | +0.771 | 36/36 |
| up_proj | 36 | 16.535 / 13.626 | 32.09% / 33.32% | +0.549 | 34/36 |
| down_proj | 36 | 17.531 / 13.913 | 32.50% / 33.48% | +1.483 | 35/36 |

### Top 15 worst modules (WELQ - EXL3, H_cal SQNR)

| module | WELQ SQNR | EXL3 SQNR | D dB | RMS | maxd |
|---|---:|---:|---:|---:|---:|
| model.layers.3.mlp.up_proj | 20.771 | 21.347 | -0.576 | 30.90% | 0.036 |
| model.layers.1.mlp.up_proj | 23.178 | 23.528 | -0.350 | 31.00% | 0.031 |
| model.layers.16.mlp.down_proj | 37.460 | 37.804 | -0.344 | 29.25% | 0.096 |
| model.layers.21.self_attn.v_proj | 16.168 | 16.474 | -0.306 | 32.67% | 0.059 |
| model.layers.22.self_attn.v_proj | 14.683 | 14.988 | -0.305 | 32.58% | 0.075 |
| model.layers.20.self_attn.v_proj | 16.369 | 16.602 | -0.233 | 32.41% | 0.057 |
| model.layers.23.self_attn.v_proj | 15.072 | 15.292 | -0.220 | 32.57% | 0.059 |
| model.layers.19.self_attn.v_proj | 15.837 | 16.053 | -0.216 | 32.31% | 0.060 |
| model.layers.24.self_attn.v_proj | 15.673 | 15.887 | -0.214 | 32.88% | 0.061 |
| model.layers.24.self_attn.q_proj | 22.515 | 22.639 | -0.124 | 32.84% | 0.061 |
| model.layers.18.self_attn.v_proj | 16.940 | 17.060 | -0.120 | 32.41% | 0.056 |
| model.layers.15.self_attn.o_proj | 15.013 | 15.101 | -0.088 | 32.35% | 0.050 |
| model.layers.21.self_attn.o_proj | 14.531 | 14.587 | -0.056 | 32.48% | 0.049 |
| model.layers.21.self_attn.q_proj | 22.119 | 22.173 | -0.054 | 32.60% | 0.059 |
| model.layers.17.self_attn.v_proj | 16.522 | 16.565 | -0.043 | 32.46% | 0.057 |

max|dW|>0.5 outliers: 1: model.layers.6.self_attn.q_proj=0.514

Historical non-packed dense-imprint references (NOT 2.01bpw packed baselines):
exp66 12.555/0.3972, exp72 11.968/0.2985, exp73 11.757/0.2877 (BF16 imprints with
unpacked BCD freedom — see exp74 audit: true packed cost bounded (2.01, 6.01] bpw).

Artifacts: scripts/{stage2_83,pack83,assemble83,make_tables83}.py;
work/{welq_sphere_v83.pt,model_v83/,packed83_*.pt}; results/{metrics83.jsonl,hf_v83.json,bpw83.json,stage2_83_timing.json,tables83.md}.
