# exp_opt33 — WELQ-Adaptive (dynamic non-uniform bit allocation)

Global Hessian-trace sweep over L0/L10: L10 trace 2.657e6 > L0 2.226e6, so
L10 is the sensitive layer. Allocation: L10 2.5 bpw, L0 1.5 bpw → exact 2.00
bpw network average (2.0078 including fp16 scales).

Implementation: 1.5 bpw = 12-bit 8-D table (4,096 entries × 8 × 2 bytes =
64 KB). 2.5 bpw = 16-bit Gosset E8 base table (1 MB) + 4-bit residual table
(16 entries, 256 bytes) = 20 bits per 8 weights; 3.0 bpw would need 24 bits and
was not used under the average cap. Both fit the 64 MB Infinity Cache.

## Full-matrix results

| layer | bpw | H-SQNR | KL-proxy | table bytes |
|---|---:|---:|---:|---:|
| L0 | 1.5 | 25.632 dB | 0.002737 | 65,536 |
| L10 | 2.5 | 34.753 dB | 0.000339 | 1,048,832 |

Net H-SQNR 30.192 dB at 2.00 bpw average. L10 nearly matches QTIP's 34.817 dB
(−0.064 dB), but L0 falls well below its 30.564 dB target because it was
deliberately down-allocated to 1.5 bpw to preserve the global average. This is
a genuine trade-off, not an across-the-board win. No CUDA, no conversion.
