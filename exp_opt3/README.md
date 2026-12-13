# exp_opt3 — fast pure-PyTorch screening bake-off

Goal: find a new 2.00 bpw method beating stock EXL3 (QTIP `mul1` trellis) on
**both** quality and encode speed, with GPU-register-decodable output.

**No CUDA/HIP code was written or compiled. No conversion was started.**

## Harness (exact reuse)

`methods/harness.py` loads the same two matrices and Hessians as
`exp_opt2/scripts/offline_eval_exl3.py`:

- L0: `model.layers.0.self_attn.q_proj.weight`, activation `tensor.1`, 512 rows.
- L10: `model.layers.10.self_attn.q_proj.weight`, activation `tensor.100`, 256 rows.
- `H = XᵀX / rows`, symmetric-averaged, undamped for reporting.
- Metrics: `H-SQNR = -10log10(tr(EHEᵀ)/tr(WHWᵀ))` via `cslq.quantize.h_weighted_error`;
  `KL-proxy = tr(EHEᵀ diag(s))/tr(WHWᵀ diag(s))` via `cslq.quantize.weighted_proxy`
  with the rank-16 teacher-logit sensitivity from `work/sensitivity.pt`.
- All four methods use the **same** block-LDLQ feedback loop and the **same**
  free post-quant fp16-scale refit (`cslq.quantize.refit_scales`) that EXL3 applies.
- Wall-clock encode time covers the whole quantisation call, including tuning and refit.

Run: `unset HSA_OVERRIDE_GFX_VERSION; ../exp_opt1/.venv/bin/python scripts/bakeoff.py`.

## Bitrate accounting (honest, all overhead)

| method | index payload | scales | metadata | effective bpw |
|---|---:|---:|---:|---:|
| QTIP (stock EXL3) | 2.000000 | 0.007813 (2×fp16/channel) | ~0 | **2.007813** |
| No-Hadamard asinh | 1.937500 (31 bits/16 w) | 0.007813 | ~0 (one fp32 warp) | **1.945313** |
| 64D polar/butterfly | 1.984375 (127 bits/64 w) | 0.007813 | 0.000153 (64 fp32 σ + 64 bytes) | **1.992341** |
| 24D Leech/Golay | 1.958333 (47 bits/24 w) | 0.007813 | ~0 | **1.966146** |

QTIP's nominal 2.00 bpw counts only the trellis payload; its fp16 scales push the
honest total to 2.0078. Every candidate is strictly under 2.00 including scales.

## Matched comparison (L0 / L10)

| method | eff bpw | L0 dB | L0 KL-proxy | L10 dB | L10 KL-proxy | encode time L0/L10 | speedup vs QTIP |
|---|---:|---:|---:|---:|---:|---:|---:|
| **QTIP (stock EXL3)** | 2.0078 | **30.564** | **0.000880** | **34.817** | **0.000333** | 2.6s / 6.0s | 1.00× |
| No-Hadamard asinh | 1.9453 | 19.172 | 0.012127 | 22.511 | 0.005656 | 9.7s / 10.1s | 0.27× / 0.59× |
| 64D polar/butterfly | 1.9923 | 17.278 | 0.018768 | 21.058 | 0.007933 | 9.0s / 9.3s | 0.29× / 0.64× |
| 24D Leech/Golay | 1.9662 | 20.702 | 0.008590 | 24.377 | 0.003672 | 8.9s / 8.1s | 0.30× / 0.74× |

Targets: L0 >30.564 dB and <0.000880; L10 >34.817 dB and <0.000333.
QTIP encode times vary between runs (2.6–6.6 s) due to JIT/system state; the
candidates are consistently slower, so the speed requirement is also unmet.

## Verdict

**None of the three candidates beats QTIP, and none is close enough to justify
deeper optimisation.** Quality gaps are 6.9–13.5 dB on H-SQNR and 4–22× on the
KL-proxy; all candidates are slower to encode.

Why each failed:

1. **No-Hadamard companding.** Keeping the heavy-tailed native distribution and
   spending only 2 bits per weight (even after an `asinh` warp) cannot match a
   shaped 256-length trellis; the warp redistributes levels but does not create
   the missing shaping gain. Outlier channels would need a sparse side channel,
   which does not fit alongside fp16 scales under 2.00 bpw.
2. **64D polar/butterfly.** An orthogonal butterfly with water-filled subchannel
   bit allocation is still a rotated scalar quantiser; without trellis-style
   sequence shaping it lands ~13 dB below QTIP. SC/list machinery affects
   channel-coding reliability, not the source-distortion gap here.
3. **24D Leech/Golay.** The Construction-A encoder is fast and table-light
   (4K-entry syndrome table), but a 2-bit-per-coordinate bounded alphabet clips
   Gaussian tails; the lattice shaping gain cannot compensate. A real 2 bpw
   Leech code needs shell-rank enumeration (LLVQ), which is a much larger build.

Consistent with the exp_opt2 finding that E8P also trails QTIP by ~2.4 dB, the
practical path remains stock trellis + cross-layer/global-target improvements
(`convert_cslq.py --no-lattice`), not a new closed-form codebook.

## Files

```
methods/harness.py    exact matrices, metrics, refit, budget, stock EXL3 runner
methods/common.py     shared block-LDLQ loop
methods/compand.py    asinh-companded scalar candidate
methods/polar.py      64D butterfly/polar candidate
methods/leech.py      Golay Construction-A Leech candidate
scripts/bakeoff.py    runs both layers, prints/writes results
results/bakeoff.json  full machine-readable results
```
