### Step 0 — Sphere8 Dk9 unroll closure (down_proj, cold-cache)

- Dk9_unroll8_ref: 624.3 us, VGPRs 159, occ~9, eff 20.2 GB/s
- Dk9_unroll8_ref_mainonly: 607.3 us, VGPRs 159, occ~9
- Dk9_unroll1: 1155.3 us, VGPRs 90, occ~16, eff 10.9 GB/s
- Dk9_unroll1_mainonly: 1140.9 us, VGPRs 90, occ~16
- Unroll-1: VGPRs 159->90, occ 9->16, but 1.85x SLOWER (624->1155 us): dependent FMA chains, not registers, are the Sphere8 wall. exp99 Dk9 (unroll8, tot incl sparse) 619.8 us reference.

### Step 1 — E8-1/4 bijection + G_test shaping sweep

- Templates: first 2384 odd-positive by ||u||^2 (lex tie-break), max u_i=7, max ||u||^2=80.
- Bijection: 610304 points (2384 templates x 256), distinct=610304, roundtrip err 0.0 (bit_error 0.0).

| config | SQNR dB | RMS % | bpw | LUT KB | max pts |
|---|---:|---:|---:|---:|---:|
| E8P_fixed16 | 9.757 | 32.521 | 2.0 | 1.0 | 65536 |
| Prefix8_A | 9.712 | 32.688 | 1.9595 | 9.14 | 599040 |
| Prefix8_B | 10.1 | 31.261 | 1.9694 | 4.66 | 305152 |
| Prefix8_C | 9.889 | 32.029 | 1.9784 | 9.28 | 608256 |
| Prefix8_D | 9.859 | 32.139 | 1.9797 | 9.31 | 610304 |
| Prefix4_C | 9.697 | 32.744 | 1.9512 | 9.28 | 608256 |
| Sphere8 K32 (exp77 B0, source-labeled) | 10.353 | ~31.9 | 2.0063 | - | - |
- Decode exactness (Prefix8_B): maxerr 0.0.
- Decode exactness (Prefix8_B): maxerr 0.0.
- Decode exactness (Prefix8_B): maxerr 0.0.
- Decode exactness (Prefix8_B): maxerr 0.0.
- Decode exactness (Prefix8_B): maxerr 0.0.
- 128-bit pack->unpack roundtrip (Prefix8_B): bad=0, bit_error=0.0.
- Best Prefix8 = Prefix8_B (10.100 dB). MSE-optimal Delta refinement around bisection point: +0.005 dB (negligible; tested).

### Step 2 — cold-cache kernels (median us / eff GB/s; rotating >=80MB pools)

| shape | prefix_load | Prefix8 T32U8g | Prefix8 T16U8g(best) | Prefix8 T32U1g | Prefix8 LDS | E8P T32 | E8P T16 | BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| q | 15.8/266.1 | 38.3/109.5 | 35.5/118.1 | 39.8/105.3 | 39.8/105.3 | 26.2/160.1 | 25.5/164.6 | 55.3/- |
| k | 11.7/89.8 | 13.7/76.4 | 15.4/68.3 | 14.4/72.8 | 15.5/67.7 | 13.0/80.9 | 13.0/80.4 | 26.9/- |
| gate | 28.6/440.0 | 79.6/158.2 | 65.2/193.0 | 67.3/187.0 | 80.1/157.1 | 47.8/263.0 | 45.2/278.6 | 169.9/- |
| down | 37.0/340.1 | 81.8/153.8 | 72.0/174.9 | 87.4/143.9 | 80.3/156.7 | 53.6/234.8 | 49.6/253.5 | 167.3/- |

Parity: 16 checks, worst cos 0.99318296, worst rel_L2 1.72e-01, worst maxdiff 7.85e+01 (all PASS ticket gates).

| kernel | VGPRs | SGPRs | priv | spill | occ~ |
|---|---:|---:|---:|---:|---:|
| E8P load | 9 | 11 | 0 | 0 | 16 |
| E8P full T32 | 99 | 12 | 0 | 0 | 15 |
| Prefix load | 9 | 11 | 0 | 0 | 16 |
| Prefix U8 T16g | 96 | 26 | 0 | 0 | 16 |
| Prefix U1 T32g | 44 | 26 | 0 | 0 | 16 |
| Prefix U2 T32g | 57 | 26 | 0 | 0 | 16 |
| Prefix U8 T32g | 96 | 26 | 0 | 0 | 16 |
| Prefix U8 T32LDS | 94 | 24 | 0 | 0 | 16 |
252-layer projection Prefix8* best-config: 15.5 ms/tok (64.4 tok/s linear-only; +WHT ~1-2ms).
252-layer projection E8P_fixed16 best: 11.1 ms/tok (90.4 tok/s linear-only; +WHT ~1-2ms).
BF16 projection (same 252, measured here): 36.4 ms/tok.
exp99 Dk9 reference (source: exp99 jsonl): down 619.8us tot, gate 592.8us, q 215.9us, k 74.5us -> 128.6 ms/tok.

### Step 3 — 4-module quality (Delta SQNR dB vs Stock EXL3 on eval Hessians; + = beats EXL3)

| module | run | dWT2 | dC4 | dOOD3 | RMS | BCD_s |
|---|---|---:|---:|---:|---:|---:|
| mlp.down_proj (L1) | v95 | +4.177 | +4.588 | +4.561 | 0.3326 | - |
| mlp.down_proj (L1) | Prefix8_B | +0.066 | +0.320 | +0.300 | 0.3535 | 17.62 |
| mlp.down_proj (L1) | E8P_fixed16 | +1.748 | +2.212 | +2.164 | 0.3834 | 17.57 |
| mlp.gate_proj (L1) | v95 | +1.390 | +1.000 | +1.188 | 0.3224 | - |
| mlp.gate_proj (L1) | Prefix8_B | +0.307 | -0.075 | +0.122 | 0.3366 | 35.65 |
| mlp.gate_proj (L1) | E8P_fixed16 | +0.260 | -0.131 | +0.066 | 0.3581 | 35.57 |
| self_attn.q_proj (L1) | v95 | +0.108 | -0.142 | -0.044 | 0.3267 | - |
| self_attn.q_proj (L1) | Prefix8_B | -0.474 | -0.689 | -0.605 | 0.3407 | 11.72 |
| self_attn.q_proj (L1) | E8P_fixed16 | -0.486 | -0.711 | -0.620 | 0.3593 | 11.61 |
| mlp.down_proj (L35) | v95 | +0.143 | -0.107 | +0.111 | 0.3215 | - |
| mlp.down_proj (L35) | Prefix8_B | -0.578 | -0.895 | -0.707 | 0.3339 | 35.43 |
| mlp.down_proj (L35) | E8P_fixed16 | -0.982 | -1.287 | -1.105 | 0.3518 | 35.3 |
