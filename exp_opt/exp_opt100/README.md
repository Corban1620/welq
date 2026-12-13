# exp100 — Phase 2D: Sphere8 floor closure + WELQ-Prefix8 (E8-1/4) codebook, native kernels, 4-module quality

ALL tables generated programmatically from exp100/results/*.jsonl ONLY (scripts/make_tables100.py).
welq_sphere_v95.pt UNCHANGED (md5 d61571d4b6bd044944ffb57624b7d65d before/after).

## Verdict
- **Step 0**: Sphere8 Dk9 #pragma-unroll-1: 159->90 VGPRs, occ 9->16, but 624->1155 us
  (1.85x SLOWER). Register pressure is not the Sphere8 wall; dependent chains are.
  Closure recorded.
- **Step 1**: E8-1/4 sign-factored bijection EXACT (610,304 points, distinct, roundtrip
  0.0; 128-bit pack roundtrip bit_error 0.0). Best tier Prefix8_B = 10.100 dB on G_test
  (seed 123, 4096x4096). **Quality sub-gate FAILS**: ticket bar >=10.70 dB and within
  0.25 dB of Sphere8 K32 (exp77 B0 = 10.353 dB source-labeled; gap 0.253 dB).
  MSE-optimal Delta refinement: +0.005 dB (no headroom). E8P_fixed16 = 9.757 dB.
- **Step 2**: Prefix8 kernel parity PASS all shapes (cos ~1.0). Best config down
  72.0 us / 175 GB/s, gate 65.2 us / 193 GB/s (8.6x/9.1x faster than exp99 Dk9;
  2.5x faster than BF16 matvec). **Speed gate FAILS** vs >=250 GB/s and <=10 ms/tok:
  projection 15.5 ms/tok (BF16 38.7 measured). E8P floor is faster (down 49.6 us /
  254 GB/s) but still <300 GB/s. VGPRs<=64 met ONLY by U1 (44) / U2 (57) variants;
  fastest U8 = 96 VGPRs (occ~16 by 1536-cap formula, 0 spills everywhere).
- **Step 3**: Prefix8_B trails v95 Sphere8 on all 4 modules (down: -4.1 dB WT2) and
  does NOT beat EXL3 cleanly (wins: gate WT2/OOD3, down1 all-neutral-positive small;
  loses: L1q all, L35down all). E8P_fixed16 surprisingly beats Prefix8_B on L1 down
  (+1.75 vs +0.07 dWT2) -- fixed 256-template richness beats header-taxed narrow tiers
  there. **Quality gate FAILS**. Both quantizers: bit_error 0.0, parity ~1e-3 (fp32).

Root cause: Prefix8 pays 2-bit header/block (16 bits/group) + 8 sign bits/block fixed
overhead; payload budget 112 vs E8P 128 and vs Sphere8 entropy-coded shells. Variable
rate recovers only part. The hardware win (division-free decode, 72us) is real but the
codebook is ~0.25 dB behind Sphere8 K32 at equal bpw, and modules amplify the gap
(down_proj worst: spikes need wide templates the budget denies).

Tables:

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

Artifacts: scripts/{step0_100,prefix100,prefix100_tail,quant100,driver100,step3_100,gemv100.cu,make_tables100}.py;
results/{step0_100,audit100,prefix100,driver100,step3_100}.jsonl + tables100.md.
Bugs fixed en route: HIP else-launch braces (x3), pybind defs dropped in copy, per-group
Delta missing from kernel (parity 0.994 -> 1.0 after dg multiply), numpy uint64 shift
casting (packer), E8P shrink convergence (~25 iters), transient CUDA invalid-kernel.
Notes: Sphere8_K32_ref computed row in prefix100.jsonl (12.853 dB) is rate-UNCONSTRAINED
CS rounding -- excluded; exp77 B0 10.353 dB used source-labeled. E8P G_test Delta at
grid edge (1.1). Prefix8 module pipeline uses rho-bisection InitB + width-feasible
240-root BCD (no per-group Delta; su_eff absorbs scale, as in locked solver).
Gate verdict for exp101: NOT triggered (both gates fail). Prefix8 remains a speed
reference; Sphere8 K32 + exp99-class kernels remain the quality path.
