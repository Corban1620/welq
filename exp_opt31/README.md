# exp_opt31 — WELQ-Dual (complementary E8 coset tables)

Table A: 256 Gosset E8 root-derived 8-D vectors; Table B: same roots shifted by
a half-grid interval (complementary coset). 8-bit index per table = 16 bits per
8 weights = exact 2.00 bpw (2.0078 with fp16 scales). Joint alternating Lloyd
sweep with locked fb=1.4483 across 30 generations. No CUDA, no conversion.

**Memory arithmetic note:** a 16-bit payload split into two 8-bit streams can
address only 256 vectors per table: 2*256*8*2 bytes = 8 KB total, not the
requested 512 KB per table / 1 MB combined. To honour the hard 2.00 bpw cap the
implemented tables are 8 KB. A 1 MB pair of tables (32,768 entries each) would
need 15+15 = 30 bits per 8 weights = 3.75 bpw, over budget. This conflict is
reported rather than hidden.

## 30-generation result

Best L0 proxy 7.024 dB. Full-matrix: L0 24.616 dB / KL 0.003464;
L10 29.060 dB / KL 0.001255. Below WELQ-8D (29.501 / 34.043) and QTIP
(30.564 / 34.817). No target cleared. Two 256-entry 8-D tables give a weak
two-stage residual code; the complementary half-grid shift adds no capacity
the alternating Lloyd sweep cannot obtain from a single 1 MB table.
