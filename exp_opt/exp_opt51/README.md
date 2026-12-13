# exp51 — Two-Sided Random Hadamard Incoherence (Stage 1)

Intervention: random sign flips on both axes before the existing per-axis
RMS scales + Hadamard transforms (din on inputs, dout on outputs, seed 42),
with the Hessian conjugated by Qsign = Had_in diag(din) Had_in for
consistency. Everything else is exp38 (8-D Gosset, fb=1.0, alpha=0.0, refit).

Note: the exp38 regulariser already applies Hadamard transforms on *both*
axes (with RMS scales); this track adds the random signs EXL3 uses.

## Stage 1 results (engine-orientation SQNR, same Hessian per module)

| module | control SQNR/RMS/maxd | incoherence SQNR/RMS/maxd |
|---|---|---|
| L0 q_proj | 30.913 dB / 33.8% / 0.095 | 30.849 dB / 34.2% / 0.108 |
| L10 q_proj | 31.042 dB / 33.1% / 0.088 | 31.040 dB / 33.1% / 0.125 |
| L1 gate_proj | 29.069 dB / 36.4% / 0.982 | **30.707 dB / 30.2% / 0.964** |
| L2 gate_proj | 28.902 dB / 33.9% / 0.873 | **30.269 dB / 29.2% / 0.794** |
| L3 gate_proj | 25.483 dB / 33.0% / 1.190 | **25.865 dB / 31.9% / 1.061** |

## Gate verdict: FAILED — Stage 2 not run

- Gate SQNR improves modestly (+0.4 to +1.6 dB) and RMS drops 1-6 pts.
- Worst coordinate delta barely moves (0.87-1.19 -> 0.79-1.06), nowhere near
  the <0.15 criterion, and SQNR stays far from the 35-42 dB tier.
- q_proj is unchanged (already spike-free).
Per protocol ("if and only if the gate clears"), the full sweep and PPL
evaluation were **not** run. Random-sign incoherence is a small SQNR/RMS
win on early gates but does not neutralise the spikes. No CUDA/ROCm written.

Artifacts: `scripts/incoh.py`, `results/stage1.json`.
