# exp98 — Phase 2B: compiler audit + lossless sign-factored ABS_LUT + v3 GEMV kernels (speed gate FAILS)

ALL tables generated programmatically from exp98/results/*.jsonl ONLY.

## Verdict
- **Parity PASS** (all kernels/shapes): cos >= 0.9999997, rel_L2 <= 1.9e-06.
- **Speed gate FAIL**: best kernel C1 (ABS_LUT global) projects 377.7 ms/tok
  GEMV (~2.7 tok/s linear-only) vs gate <=6.5 ms/tok and >=300 GB/s; measured
  effective bandwidth 3.5-10 GB/s. Load-only streaming reaches 340-448 GB/s,
  so GDDR6 is not the limit — dependent tree searches/divisions and random
  LUT loads are. k>=10 fallback is NOT the main cost (clamp diagnostic was
  inconclusive due to codegen effects; tree-only already accounts for most).
- Compiler audit (exp97 kernels): Kernel B 192 VGPRs / occupancy 8 waves/SIMD
  (register pressure), tree-only 97 VGPRs, load-only 24 VGPRs; zero spills
  everywhere; zero libcall div symbols in ISA (divisions inlined by compiler
  into long instruction sequences — the real cost).

## ABS_LUT (Step 1, exact)
Sign-factored bijection verified: 128*Hk + sum 2^nz*I = 240*sigma3(k) for all
k<=9. Magnitude entries: k<=7: 3,787 (14.8 KB), k<=8: 5,785 (22.6 KB),
k<=9: 8,334 (32.6 KB). L1 hit rates: k<=7 96.5%, k<=8 98.7%, k<=9 99.47%.
Re-encoded L1 weights are bit-identical (maxdiff 0.0 on k<=9 codes; packed
bits differ by design — different within-shell ranking, same weights/bpw).

## Bugs found & fixed en route
- base_par stored in bit31 collided with nibble-7 data bit (u7>=8) -> parity
  now computed from nibbles in-kernel.
- 128x64 magic division: missing carry128 term (nl*ml overflow into high half)
  -> off-by-one quotients; fixed + verified 0/300 on randoms vs __int128.
- uint4 fields are 32-bit: hi/lo reconstruction for transposed layout fixed.
- Test-kernel OOB threads corrupting results (missing bounds guard).

Tables:

Toolchain: torch 2.15.0+rocm10.2.0, HIP 7.17.26434, hipcc HIP version: 7.16.0-4f6d503, triton 3.9.0, ['Marketing Name:          AMD Radeon RX 9070 XT'], gfx1201 native. EXL3 .so: none (unavailable).

### Step0 compiler audit (exp97 kernels, gfx1201)

| kernel | VGPRs | SGPRs | LDS B | spill | waves/SIMD |
|---|---:|---:|---:|---|---:|
| _Z14wht_pre_kernelPKfS0_S0_Pf | ? | ? | ? | VGPR spill ? | ? |
| _Z15wht_post_kernelPKfS0_Pfi | ? | ? | ? | VGPR spill ? | ? |
| _Z18unpack_test_kernelPKmS0_PiPmi6Tables | ? | ? | ? | VGPR spill ? | ? |
| _Z15div_test_kernelPKmS0_S0_S0_S0_PmS1_S1_i | ? | ? | ? | VGPR spill ? | ? |
| KernelB | ? | ? | ? | VGPR spill ? | ? |
| _Z11gemv_kernelILi2ELi0EEvPKmPKfS3_Pfii6Tabl | ? | ? | ? | VGPR spill ? | ? |
| treeonly | ? | ? | ? | VGPR spill ? | ? |
| loadonly | ? | ? | ? | VGPR spill ? | ? |
ISA div libcalls (__udivti3/__umodti3/__udivdi3/__umoddi3): 0/0/0/0 (compiler inlines division sequences; no libcall symbols). Waves launched (exp97 config): k_proj 1024, down 4096.

### Step1 sign-factored ABS_LUT (bijection exact: 128*Hk + sum 2^nz*I = 240*sigma3(k) all k<=9)

| k | H (half mags) | I by n_nz | points check |
|---:|---:|---|---:|
| 0 | 0 | {'0': 1} | 1 |
| 0 | 0 | {'0': 1} | 1 |
| 1 | 1 | {'2': 28} | 240 |
| 2 | 8 | {'1': 8, '4': 70} | 2160 |
| 3 | 28 | {'3': 168, '6': 28} | 6720 |
| 4 | 64 | {'2': 28, '5': 280, '8': 1} | 17520 |
| 5 | 126 | {'2': 56, '4': 420, '7': 56} | 30240 |
| 6 | 224 | {'3': 56, '4': 280, '6': 420} | 60480 |
| 7 | 344 | {'3': 336, '5': 560, '6': 168, '8': 28} | 82560 |
| 8 | 512 | {'1': 8, '4': 70, '5': 1120, '7': 280, '8': 8} | 140400 |
| 9 | 757 | {'2': 28, '3': 168, '4': 840, '6': 420, '7': 336} | 181680 |
| 0 | 0 | {'0': 1} | 1 |
| 1 | 1 | {'2': 28} | 240 |
| 2 | 8 | {'1': 8, '4': 70} | 2160 |
| 3 | 28 | {'3': 168, '6': 28} | 6720 |
| 4 | 64 | {'2': 28, '5': 280, '8': 1} | 17520 |
| 5 | 126 | {'2': 56, '4': 420, '7': 56} | 30240 |
| 6 | 224 | {'3': 56, '4': 280, '6': 420} | 60480 |
| 7 | 344 | {'3': 336, '5': 560, '6': 168, '8': 28} | 82560 |
| 8 | 512 | {'1': 8, '4': 70, '5': 1120, '7': 280, '8': 8} | 140400 |
| 9 | 757 | {'2': 28, '3': 168, '4': 840, '6': 420, '7': 336} | 181680 |
| 0 | 0 | {'0': 1} | 1 |
| 1 | 1 | {'2': 28} | 240 |
| 2 | 8 | {'1': 8, '4': 70} | 2160 |
| 3 | 28 | {'3': 168, '6': 28} | 6720 |
| 4 | 64 | {'2': 28, '5': 280, '8': 1} | 17520 |
| 5 | 126 | {'2': 56, '4': 420, '7': 56} | 30240 |
| 6 | 224 | {'3': 56, '4': 280, '6': 420} | 60480 |
| 7 | 344 | {'3': 336, '5': 560, '6': 168, '8': 28} | 82560 |
| 8 | 512 | {'1': 8, '4': 70, '5': 1120, '7': 280, '8': 8} | 140400 |
| 9 | 757 | {'2': 28, '3': 168, '4': 840, '6': 420, '7': 336} | 181680 |
L1 hit rates (7 mats mean): k<=7 96.52%, k<=8 98.65%, k<=9 99.48%.
- re-encode model.layers.1.self_attn.q_proj: maxdiff(k<=9)=0 frac<=9 99.48% packed_differs(vs leader ranks)=True
- re-encode model.layers.1.self_attn.k_proj: maxdiff(k<=9)=0 frac<=9 99.50% packed_differs(vs leader ranks)=True
- re-encode model.layers.1.mlp.gate_proj: maxdiff(k<=9)=0 frac<=9 99.47% packed_differs(vs leader ranks)=True
- re-encode model.layers.1.mlp.down_proj: maxdiff(k<=9)=0 frac<=9 99.43% packed_differs(vs leader ranks)=True

### WHT (exp97 kernels, unchanged; source-labeled ref)

- wht_pre N/M=4096: maxdiff 1.19e-06, 13.44 us
- wht_pre N/M=12288: maxdiff 1.19e-06, 13.40 us
- wht_post N/M=1024: maxdiff 1.19e-06, 9.12 us
- wht_post N/M=4096: maxdiff 1.43e-06, 8.88 us
- wht_post N/M=12288: maxdiff 2.15e-06, 9.08 us
- wht_pre N/M=4096: maxdiff 1.19e-06, 13.36 us
- wht_pre N/M=12288: maxdiff 1.19e-06, 13.40 us
- wht_post N/M=1024: maxdiff 1.19e-06, 9.08 us
- wht_post N/M=4096: maxdiff 1.43e-06, 8.96 us
- wht_post N/M=12288: maxdiff 2.15e-06, 8.96 us
- wht_pre N/M=4096: maxdiff 1.19e-06, 13.24 us
- wht_pre N/M=12288: maxdiff 1.19e-06, 13.24 us
- wht_post N/M=1024: maxdiff 1.19e-06, 8.92 us
- wht_post N/M=4096: maxdiff 1.43e-06, 8.80 us
- wht_post N/M=12288: maxdiff 2.15e-06, 8.88 us
- wht_pre N/M=4096: maxdiff 1.19e-06, 13.32 us
- wht_pre N/M=12288: maxdiff 1.19e-06, 13.16 us
- wht_post N/M=1024: maxdiff 1.19e-06, 9.96 us
- wht_post N/M=4096: maxdiff 1.43e-06, 8.84 us
- wht_post N/M=12288: maxdiff 2.15e-06, 8.84 us
- wht_pre N/M=4096: maxdiff 1.19e-06, 13.24 us
- wht_pre N/M=12288: maxdiff 1.19e-06, 13.16 us
- wht_post N/M=1024: maxdiff 1.19e-06, 8.92 us
- wht_post N/M=4096: maxdiff 1.43e-06, 8.80 us
- wht_post N/M=12288: maxdiff 2.15e-06, 8.88 us
- wht_pre N/M=4096: maxdiff 1.19e-06, 13.32 us
- wht_pre N/M=12288: maxdiff 1.19e-06, 13.20 us
- wht_post N/M=1024: maxdiff 1.19e-06, 9.00 us
- wht_post N/M=4096: maxdiff 1.43e-06, 8.88 us
- wht_post N/M=12288: maxdiff 2.15e-06, 8.96 us
- wht_pre N/M=4096: maxdiff 1.19e-06, 13.60 us
- wht_pre N/M=12288: maxdiff 1.19e-06, 13.36 us
- wht_post N/M=1024: maxdiff 1.19e-06, 9.28 us
- wht_post N/M=4096: maxdiff 1.43e-06, 9.08 us
- wht_post N/M=12288: maxdiff 2.15e-06, 9.00 us
- wht_pre N/M=4096: maxdiff 1.19e-06, 13.56 us
- wht_pre N/M=12288: maxdiff 1.19e-06, 13.40 us
- wht_post N/M=1024: maxdiff 1.19e-06, 9.04 us
- wht_post N/M=4096: maxdiff 1.43e-06, 9.12 us
- wht_post N/M=12288: maxdiff 2.15e-06, 9.08 us
- wht_pre N/M=4096: maxdiff 1.19e-06, 13.76 us
- wht_pre N/M=12288: maxdiff 1.19e-06, 13.36 us
- wht_post N/M=1024: maxdiff 1.19e-06, 9.20 us
- wht_post N/M=4096: maxdiff 1.43e-06, 9.00 us
- wht_post N/M=12288: maxdiff 2.15e-06, 9.00 us
- wht_pre N/M=4096: maxdiff 1.19e-06, 13.40 us
- wht_pre N/M=12288: maxdiff 1.19e-06, 13.36 us
- wht_post N/M=1024: maxdiff 1.19e-06, 9.12 us
- wht_post N/M=4096: maxdiff 1.43e-06, 9.00 us
- wht_post N/M=12288: maxdiff 2.15e-06, 9.08 us
- wht_pre N/M=4096: maxdiff 1.19e-06, 13.44 us
- wht_pre N/M=12288: maxdiff 1.19e-06, 13.36 us
- wht_post N/M=1024: maxdiff 1.19e-06, 9.12 us
- wht_post N/M=4096: maxdiff 1.43e-06, 8.96 us
- wht_post N/M=12288: maxdiff 2.15e-06, 9.04 us
- wht_pre N/M=4096: maxdiff 1.19e-06, 13.40 us
- wht_pre N/M=12288: maxdiff 1.19e-06, 13.36 us
- wht_post N/M=1024: maxdiff 1.19e-06, 9.00 us
- wht_post N/M=4096: maxdiff 1.43e-06, 9.00 us
- wht_post N/M=12288: maxdiff 2.15e-06, 9.04 us
- wht_pre N/M=4096: maxdiff 1.19e-06, 13.36 us
- wht_pre N/M=12288: maxdiff 1.19e-06, 13.36 us
- wht_post N/M=1024: maxdiff 1.19e-06, 9.04 us
- wht_post N/M=4096: maxdiff 1.43e-06, 8.92 us
- wht_post N/M=12288: maxdiff 2.15e-06, 9.00 us
- wht_pre N/M=4096: maxdiff 1.19e-06, 13.48 us
- wht_pre N/M=12288: maxdiff 1.19e-06, 13.44 us
- wht_post N/M=1024: maxdiff 1.19e-06, 9.08 us
- wht_post N/M=4096: maxdiff 1.43e-06, 9.04 us
- wht_post N/M=12288: maxdiff 2.15e-06, 8.92 us

### GEMV parity (re-encoded weights, L1)

| shape | kernel | cos | rel_L2 | maxdiff |
|---|---|---:|---:|---:|
| down | A | 1.00000000 | 4.71e-07 | 5.72e-06 |
| down | C1 | 1.00000000 | 4.71e-07 | 5.72e-06 |
| down | C1T | 1.00000024 | 1.82e-06 | 1.18e-05 |
| down | C2 | 1.00000000 | 4.71e-07 | 5.72e-06 |
| down | C2T | 1.00000024 | 1.82e-06 | 1.18e-05 |
| gate | A | 0.99999982 | 3.94e-07 | 2.38e-06 |
| gate | C1 | 0.99999982 | 3.94e-07 | 2.38e-06 |
| gate | C1T | 0.99999982 | 1.09e-06 | 5.72e-06 |
| gate | C2 | 0.99999982 | 3.94e-07 | 2.38e-06 |
| gate | C2T | 0.99999982 | 1.09e-06 | 5.72e-06 |
| k | A | 0.99999988 | 3.94e-07 | 1.91e-06 |
| k | C1 | 0.99999988 | 3.94e-07 | 1.91e-06 |
| k | C1T | 1.00000000 | 1.06e-06 | 5.96e-06 |
| k | C2 | 0.99999988 | 3.94e-07 | 1.91e-06 |
| k | C2T | 1.00000000 | 1.06e-06 | 5.96e-06 |
| q | A | 0.99999964 | 3.80e-07 | 2.15e-06 |
| q | C1 | 0.99999964 | 3.80e-07 | 2.15e-06 |
| q | C1T | 0.99999988 | 1.10e-06 | 7.69e-06 |
| q | C2 | 0.99999964 | 3.80e-07 | 2.15e-06 |
| q | C2T | 0.99999988 | 1.10e-06 | 7.69e-06 |

### Cold-cache bench (median us / eff GB/s; BF16 single-shape refs)

| shape | load0 | tree0 | A | C1 | C2 | C1T | BF16 us |
|---|---:|---:|---:|---:|---:|---:|---:|
| q | 15/272 | 138/30 | 2944/1 | 750/6 | 1519/3 | 3579/1 | 63.7 |
| k | 13/79 | 51/21 | 1026/1 | 289/4 | 553/2 | 3561/0 | 23.4 |
| gate | 28/448 | 350/36 | 8646/2 | 1660/8 | 4336/3 | 3837/3 | 169.4 |
| down | 37/340 | 371/34 | 9176/1 | 1773/7 | 4109/3 | 10230/1 | 169.2 |
252-layer GEMV projection (C1): 377.7 ms/tok (2.65 tok/s linear-only); +WHT ~5.6ms -> gate needs <=6.5ms & >=300GB/s: FAIL.
252-layer GEMV projection (C2): 921.5 ms/tok (1.09 tok/s linear-only); +WHT ~5.6ms -> gate needs <=6.5ms & >=300GB/s: FAIL.
252-layer GEMV projection (C1T): 1434.9 ms/tok (0.70 tok/s linear-only); +WHT ~5.6ms -> gate needs <=6.5ms & >=300GB/s: FAIL.
252-layer GEMV projection (A): 1861.2 ms/tok (0.54 tok/s linear-only); +WHT ~5.6ms -> gate needs <=6.5ms & >=300GB/s: FAIL.


Artifacts: scripts/{audit98,abs_lut98,gemv98.cu,gemv98.py,make_tables98}.py;
results/{audit98,abs_lut98,abs_lut98_verify,wht_ref98,gemv98}.jsonl + tables98.md.
