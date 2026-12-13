# exp_opt37 — Real-weight sanitisation pass

Clean baseline intended to isolate the earlier perplexity collapse:

- `fb = 1.0`, `alpha = 0.0` (no over-unity feedback, no cross-lane diffusion)
- uniform 2.00 bpw payload on all 252 linear matrices (2.0063 bpw including
  fp16 per-channel scales); no 1.50 bpw `down_proj`
- 4 position-specific 4-D sub-lattice tables (4 x 256 x 4 = 4096 floats;
  16 KiB as fp32 / 8 KiB as fp16), 8 bits per 4 weights
- fresh per-module input-activation Hessians captured from the BF16 source
  on one calibration sequence (512 subsampled rows), engine orientation
  `W_t = W_hf.T`, block-LDLQ + free fp16 scale refit
- per-module raw RMS error, H-SQNR and KL-proxy logged in
  `results/metrics.jsonl`

## Results

Full sweep: **297.1 s** for 252 matrices. Paired WikiText-2 evaluation is
1024-context, 20 windows, against the same cached BF16 teacher logits as
stock EXL3 (`exp_opt1/work/eval/2.0`).

| metric | stock EXL3 2.00 bpw | exp37 clean uniform 2.00 bpw |
|---|---:|---:|
| WT2 student PPL | 12.096 | **809.86** |
| WT2 KLD (nats/token) | 0.3116 | **4.9863** |
| teacher PPL | 10.213 | 10.213 |
| raw RMS weight error (mean) | — | **33.0%** |
| raw RMS weight error (max) | — | 70.1% (L1 gate_proj) |
| H-SQNR (mean / min) | — | 19.80 dB / 11.82 dB |
| KL-proxy (mean) | — | 0.01798 |

By kind (raw RMS mean / H-SQNR mean): attention 33.1% / 19.91 dB,
gate 34.4% / 22.34 dB, up 32.3% / 17.82 dB, down 32.3% / 18.79 dB.
Down-proj at full 2.00 bpw is not the outlier; every group sits near 32% raw RMS.

## Interpretation

The sanitised baseline does **not** return to sane perplexity, so the
over-unity-feedback hypothesis is not confirmed as the sole root cause.
Removing `fb`/`alpha` and the 1.50 bpw down-proj did not bring raw RMS below
the 12-45% danger zone (mean 33.0%). The result is far better than the earlier
broken imprints (8.1e5 / 6.6e7 / 1.2e9 PPL), but those runs also had orientation
and Hessian-indexing faults, so the improvement cannot be credited to the
feedback change alone. Do not re-introduce the 1 MB 8-D codebook yet: first run
a one-variable fb toggle under this corrected harness and compare stock EXL3
dequantised raw RMS / H-SQNR under identical Hessians.

Artifacts: `scripts/sanitize.py`, `results/summary.json`,
`results/metrics.jsonl`, `results/hf_uniform.json`,
`work/model_uniform2bpw/`.
