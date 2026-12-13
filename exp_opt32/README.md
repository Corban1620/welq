# exp_opt32 — WELQ-Pack (2D cross-channel tiling)

Loaded the verified 1 MB Gosset E8 checkpoint from exp_opt29. 8-D blocks were
tiled as 2 rows x 4 columns across adjacent channels; a simulated wave-lane
cascade passed horizontal and vertical reconstruction carries between tiles.
30-generation feedback sweep fb 1.10–1.26 with NaN-safe clipping. No CUDA, no conversion.

## Result (exact harness, 2.0078 bpw)

| layer | H-SQNR | KL-proxy |
|---|---:|---:|
| L0 | 13.792 dB | 0.042318 |
| L10 | 15.450 dB | 0.029470 |

Best L0 proxy 5.079 dB at fb≈1.10; the proxy collapsed to -19.97 dB at
fb=1.2545 before clipping. Catastrophic regression versus static WELQ-8D
(29.501 / 34.043). Diagnosis: passing reconstruction carries between adjacent
channel lanes corrupts the Hessian-aligned E8 geometry, and over-unity feedback
amplifies the cross-talk into an error cascade. 2D tiling cannot be combined
with this static codebook without re-training the lattice under the same
cross-talk operator. No target claimed.
