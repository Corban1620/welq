# exp_opt73 — Surgical FP32-Gram & L0 k_proj Fix + Native WELQ Packed Round-Trip

No 252-matrix rerun. Only affected modules touched: L0 k_proj, L34 down, L35 down.
No EXL3-trellis packing, no kernels. H_cal = train windows 0..127 (131,072 tok),
H_eval = held-out train windows 128..191 (65,536 tok), both strict fp32 streaming
grams (1 layer at a time, X^T X accumulated online in fp32, divided by n_tokens;
down_proj gram = 12288^2 fp32 = 604 MB). Disjointness vs WT2-test eval starts asserted.

## Part 1 — Forensic audit of exp72 (results/audit73.json)

exp72 metrics.jsonl stores iter0_rms (not iter0 SQNR) and no Dc/gram fields;
Dc/gram forensics below come from Part 2 fp32 recapture of the flagged modules.

- Gap > +0.50 dB vs EXL3: exactly ONE module — L0 k_proj +5.231 (20.737 vs 25.968),
  RMS 0.3166, max|dW| 0.0935, fb05=False, trig proactive 0 / revert 3,
  iter0_rms 0.3166 == final RMS (BCD never accepted a pass). Next worst L2 up +0.437.
- max|dW| > 0.50: exactly ONE — L34 down 0.8197 (imprint bf16), SQNR 23.579
  (ahead of EXL3 20.767, gap -2.812), iter0_rms 0.3354, trig 0/0, fb05=False.
- NaN SQNR (fp16 gram overflow): exactly ONE — L35 down (NaN for ours and EXL3).
  fp32 recapture: max|H| = 87,705.8 > fp16 max 65,504 (inf in exp72 storage);
  diag max/median = 152,046 (>1e5 saturation threshold). Other recaptured grams:
  L34 down max|H| 3,559.9 ratio 3,675.9 (finite, no overflow); L0 k gram max|H|
  0.01217 ratio 123.8. Gram stats were not persisted for the other 249 modules
  in exp72, so saturation screening beyond the NaN flag is only possible on
  recaptured modules — stated honestly, not silently assumed clean.

## Part 2 — Root causes (results/diag73.jsonl, diag73b.jsonl, diag73c.jsonl)

### L0 k_proj — root cause: LDLQ damping-base floor 1e-2 (2000x overdamped)
`diag60.quantize_incoh_mode` uses `base=max(diag(Hs).mean(),1e-2)`. For L0k the
rotated/scaled Hessian diag mean is 1.23e-7, so damping 0.025*1e-2=2.5e-4 is
~2000x the Hessian scale: LDLQ error feedback is effectively switched off and
iter0 stalls at 20.737 dB. BCD then reverts every pass (RMS limit 0.335;
no-limit single passes reach only 22.18 dB at RMS 0.354), leaving iter0 untouched.
Exonerated: Dc (max 3.336, 0% at cap — cap 4/8/15 results identical; Dc-off
slightly worse 20.615; guardrail never triggered); refit (no-refit 20.035, worse);
alpha 0.5 (20.379, worse); plain exp38 engine (20.606, worse). Note on gamma:
in bcd_v71 gamma is the diagonal damping lambda=gamma*mean(diag(H)) — LOWER
gamma = STRONGER steps. The suggested [0.40,0.25,0.15,0.10] schedule still
reverts x3; the winning direction is HIGHER gamma.
Fix: base_floor=0 (relative damping). mult 0.5 rung iter0: 25.288/24.775 dB,
RMS 0.3259. Then high-gamma BCD (0.8,0.6,0.5,0.4,0.3,0.2, P6) -> winner below.

### L34 down — maxd element pre-exists BCD, at iter0
Guardrail fires (Dc-path RMS > 1.02x exp38 base -> no-Dc incoh fallback in both
exp72 and fp32 rerun). iter0 already has maxd 0.7346 at (row 2276, col 182):
src -0.7109 -> quantized -1.4453. BCD std reproduces exp72 on fp32 H (23.578).
Single-element clip (error to +-0.5) applied in patch; SQNR unchanged.

### L35 down — fp16 gram overflow (confirmed), fp32 path healthy
exp72: gram inf in fp16 storage -> Cholesky ladder failed -> identity-H sign
fallback, NaN metrics. fp32: guardrail no-Dc fallback at iter0 (24.932 cal),
BCD low-gamma -> winner below. Dc max hits cap 15 on 1/12288 channels only.

### Before/after (bf16 winner tensors; SQNR cal/evl dB, RMS)
| module | exp72 imprint (fp32 H) | winner | EXL3 (fp32 H) | gate |
|---|---|---|---|---|
| L0 k | 20.737/20.686, .3166 | **27.434/26.710, .2867**, maxd .1055 | 25.968/25.900, .3279 | PASS (+6.70 cal; beats EXL3) |
| L34 down | 23.578/21.442, .2931, maxd .8203 | **23.577/21.440, .2931**, maxd .6055 post-clip | 20.767/20.492, .2965 | PASS (maintained; maxd .82->.61) |
| L35 down | NaN (fp16 inf) | **26.039/24.342, .2763**, maxd .1532 | 23.691/23.480, .2768 | PASS (finite; beats EXL3) |

## Part 3 — Surgical patch + paired WT2 (gate passed; results/patch73.json, hf_v73.json)

model_v73 = copy of model_v72 with ONLY the 3 modules overwritten (HF orientation,
no transpose; shapes asserted vs BF16 source; shard-reload RMS diff vs candidate
metrics = 0.0 <= 1e-5 on all patched modules).

| model | WT2 PPL | KLD |
|---|---|---|
| teacher BF16 | 10.213 | 0 |
| **exp73** | **11.757** | **0.2877** |
| exp72 | 11.968 | 0.2985 |
| stock EXL3 | 12.096 | 0.3116 |

-0.212 PPL / -0.0108 KLD vs exp72 from 3 patched matrices. Still a BF16 imprint
(not packed); payload accounting unchanged at ~2.01 bpw (Part 4).

## Part 4 — Native WELQ packed format, L1 round-trip (work/welq_pack_L1.pt, results/pack73.json)

Format (engine orientation M=input rows, N=output cols): shared C [65536,8] fp16
(1,048,576 B once) + per matrix indices [M,N//8] uint16, su2 [M] fp16 (post-refit
row scales), sv2 [N] fp16 (post-refit col scales — REQUIRED by the real pipeline,
beyond the spec's single s vector), Dc [M] fp16 or None (cap15 alpha0.25 pre-scale;
L1 down took the no-Dc guardrail path -> None), din[M]/dout[N] packed-bit signs,
g folded into refit scales. Ladder mult 0.025 used for all 7 L1 matrices.

Round-trip (decode purely from reloaded welq_pack_L1.pt):
- vs dense iter0 of same run: max|diff| 1.7e-4..6.1e-4 per matrix — fp16 scale
  storage rounding only. Writer/reader validated.
- vs model_v73 BF16 imprint: max|diff| 0.079 (v) .. 0.447 (down); RMS-rel diff
  0.227..0.422. NOT zero, and not rounding: BCD refinement is dense weight-space
  optimization (accepted blocks become s*C[idx] in HF space with per-block fp
  scales that the packed format does not store; untouched blocks keep iter0
  lattice values). The spec'd packed format therefore represents iter0 quality,
  not BCD/imprint quality. Shipping BCD gains packed would need per-(row,block)
  scales (~+2 bpw at fp16) or an on-lattice refinement — future work, not done here.
- Payload (extrapolated to all 252, 6,945,767,424 params; codebook counted once):
  full spec w/ Dc+signs 1,745,941,504 B = **2.0109 bpw**; signs seed-derivable
  (incoh.signs seed 42; 3 distinct lengths = 2,176 B shared once) -> **2.0106 bpw**;
  without Dc 2.0079 bpw. L1 alone: 48,444,672 B excl. codebook.

## Artifacts
scripts/{diag73,diag73b,diag73c,patch73,pack73}.py; results/{audit73,diag73,diag73b,diag73c,patch73,hf_v73,pack73}.json*, logs; work/{grams73.pt,grams_L1_73.pt,cand_*.pt,model_v73/,welq_pack_L1.pt}.
