# exp97 — Phase 2A: native gfx1201 Sphere8 GEMV kernels (parity PASS, speed gate FAIL)

ALL tables generated programmatically from exp97/results/*.jsonl ONLY.

## Verdict
- **Parity PASS** both kernels on all 4 shapes: cos >= 0.9999997, rel_L2 <= 4.4e-07,
  maxdiff <= 3.9e-06 (gates: cos>=0.99999, rel<=5e-4, max<=1e-2).
- **Speed gate FAIL**: Kernel B (LUT hybrid) best at 5.4-8.7 GB/s effective
  (gate >=300 GB/s); projected 252-layer linear time ~376 ms/tok (B) vs
  <=6.5 ms gate and ~43 ms/tok measured BF16 dense. Leader-enumerative decode
  (tree search + divisions + random LUT loads) is latency/ALU-bound on RDNA4
  in this implementation; load-only streaming reaches 346-439 GB/s, so the
  memory system is not the limit — decode dependency chains are.
- Breakdown (down): load-only 36us (346 GB/s) -> tree-only 317us (40 GB/s)
  -> +LUT/FMA 1708us (7.4 GB/s); pure-ALU unrank (A) 8353us. Tree decode and
  dependent LUT loads dominate; unrank local-array loops dominate A.
- WHT: parity <=2.2e-06; pre 13.4us / post 8.9us per projection (launch-bound,
  single-block kernels) — negligible vs GEMV time at current speeds.
- EXL3 ROCm kernel: not available (no .so in vendor); BF16 + roofline used.

## What would be needed (next steps, not done here)
- Software-pipelined LUT prefetch (decode next group while loading current),
  multiple rows per wave with register-blocked groups, binary-search-free
  shell extraction via precomputed per-K magic tables in registers/LDS,
  unrank via constant-trip register loops (A path), and uint4 packed loads
  with wider grid occupancy. Even then, 300 GB/s effective needs ~34 cycles/
  group/lane budget — tree decode alone measured ~280us over load-only.

Tables:

Toolchain: torch 2.15.0+rocm10.2.0, HIP 7.17.26434, hipcc HIP version: 7.16.0-4f6d503, triton 3.9.0, device AMD Radeon RX 9070 XT (Name:                    gfx1201), native gfx1201 compile (no HSA_OVERRIDE). EXL3 ROCm kernel .so: none found in vendor -> unavailable; BF16 + 640 GB/s roofline comparison used.

L1 shell hit-rate: frac k<=9 = 0.9947 over 24,117,248 codes (LUT-eligible). Per-matrix: q_proj 99.48%, k_proj 99.50%, v_proj 99.49%, o_proj 99.47%, gate_proj 99.47%, up_proj 99.48%, down_proj 99.43%.

### BF16 B=1 baselines (cold rotating pools >=260 MB)

| shape | median us | eff GB/s | % peak |
|---|---:|---:|---:|
| q_o | 63.7 | 526.6 | 82.3 |
| k_v | 23.4 | 359.1 | 56.1 |
| gate_up | 169.4 | 594.4 | 92.9 |
| down | 169.2 | 594.8 | 92.9 |

### WHT microbench (parity vs torch reference)

| kernel | size | maxdiff | median us |
|---|---|---:|---:|
| wht_pre | 4096 | 1.19e-06 | 13.44 |
| wht_pre | 12288 | 1.19e-06 | 13.40 |
| wht_post | 1024 | 1.19e-06 | 9.12 |
| wht_post | 4096 | 1.43e-06 | 8.88 |
| wht_post | 12288 | 2.15e-06 | 9.08 |
| wht_pre | 4096 | 1.19e-06 | 13.36 |
| wht_pre | 12288 | 1.19e-06 | 13.40 |
| wht_post | 1024 | 1.19e-06 | 9.08 |
| wht_post | 4096 | 1.43e-06 | 8.96 |
| wht_post | 12288 | 2.15e-06 | 8.96 |
| wht_pre | 4096 | 1.19e-06 | 13.24 |
| wht_pre | 12288 | 1.19e-06 | 13.24 |
| wht_post | 1024 | 1.19e-06 | 8.92 |
| wht_post | 4096 | 1.43e-06 | 8.80 |
| wht_post | 12288 | 2.15e-06 | 8.88 |
| wht_pre | 4096 | 1.19e-06 | 13.32 |
| wht_pre | 12288 | 1.19e-06 | 13.16 |
| wht_post | 1024 | 1.19e-06 | 9.96 |
| wht_post | 4096 | 1.43e-06 | 8.84 |
| wht_post | 12288 | 2.15e-06 | 8.84 |
| wht_pre | 4096 | 1.19e-06 | 13.24 |
| wht_pre | 12288 | 1.19e-06 | 13.16 |
| wht_post | 1024 | 1.19e-06 | 8.92 |
| wht_post | 4096 | 1.43e-06 | 8.80 |
| wht_post | 12288 | 2.15e-06 | 8.88 |
| wht_pre | 4096 | 1.19e-06 | 13.32 |
| wht_pre | 12288 | 1.19e-06 | 13.20 |
| wht_post | 1024 | 1.19e-06 | 9.00 |
| wht_post | 4096 | 1.43e-06 | 8.88 |
| wht_post | 12288 | 2.15e-06 | 8.96 |
| wht_pre | 4096 | 1.19e-06 | 13.60 |
| wht_pre | 12288 | 1.19e-06 | 13.36 |
| wht_post | 1024 | 1.19e-06 | 9.28 |
| wht_post | 4096 | 1.43e-06 | 9.08 |
| wht_post | 12288 | 2.15e-06 | 9.00 |
| wht_pre | 4096 | 1.19e-06 | 13.56 |
| wht_pre | 12288 | 1.19e-06 | 13.40 |
| wht_post | 1024 | 1.19e-06 | 9.04 |
| wht_post | 4096 | 1.43e-06 | 9.12 |
| wht_post | 12288 | 2.15e-06 | 9.08 |
| wht_pre | 4096 | 1.19e-06 | 13.76 |
| wht_pre | 12288 | 1.19e-06 | 13.36 |
| wht_post | 1024 | 1.19e-06 | 9.20 |
| wht_post | 4096 | 1.43e-06 | 9.00 |
| wht_post | 12288 | 2.15e-06 | 9.00 |
| wht_pre | 4096 | 1.19e-06 | 13.40 |
| wht_pre | 12288 | 1.19e-06 | 13.36 |
| wht_post | 1024 | 1.19e-06 | 9.12 |
| wht_post | 4096 | 1.43e-06 | 9.00 |
| wht_post | 12288 | 2.15e-06 | 9.08 |
| wht_pre | 4096 | 1.19e-06 | 13.44 |
| wht_pre | 12288 | 1.19e-06 | 13.36 |
| wht_post | 1024 | 1.19e-06 | 9.12 |
| wht_post | 4096 | 1.43e-06 | 8.96 |
| wht_post | 12288 | 2.15e-06 | 9.04 |
| wht_pre | 4096 | 1.19e-06 | 13.40 |
| wht_pre | 12288 | 1.19e-06 | 13.36 |
| wht_post | 1024 | 1.19e-06 | 9.00 |
| wht_post | 4096 | 1.43e-06 | 9.00 |
| wht_post | 12288 | 2.15e-06 | 9.04 |
| wht_pre | 4096 | 1.19e-06 | 13.36 |
| wht_pre | 12288 | 1.19e-06 | 13.36 |
| wht_post | 1024 | 1.19e-06 | 9.04 |
| wht_post | 4096 | 1.43e-06 | 8.92 |
| wht_post | 12288 | 2.15e-06 | 9.00 |
| wht_pre | 4096 | 1.19e-06 | 13.48 |
| wht_pre | 12288 | 1.19e-06 | 13.44 |
| wht_post | 1024 | 1.19e-06 | 9.08 |
| wht_post | 4096 | 1.43e-06 | 9.04 |
| wht_post | 12288 | 2.15e-06 | 8.92 |

### GEMV parity (vs PyTorch fp32 unpacked reference, L1 matrices)

| shape | kernel | cos | rel_L2 | maxdiff |
|---|---|---:|---:|---:|
| down | A-ALU | 0.99999970 | 4.44e-07 | 3.81e-06 |
| down | B-LUT | 0.99999970 | 4.44e-07 | 3.81e-06 |
| gate | A-ALU | 0.99999976 | 3.61e-07 | 2.80e-06 |
| gate | B-LUT | 0.99999976 | 3.61e-07 | 2.80e-06 |
| k | A-ALU | 0.99999994 | 3.71e-07 | 2.15e-06 |
| k | B-LUT | 0.99999994 | 3.71e-07 | 2.15e-06 |
| q | A-ALU | 0.99999976 | 3.78e-07 | 2.38e-06 |
| q | B-LUT | 0.99999976 | 3.78e-07 | 2.38e-06 |

### Cold-cache GEMV bench (rotating >=80 MB packed pools)

| shape | load-only us (GB/s) | tree-only us (GB/s) | A us (GB/s) | B us (GB/s) | BF16 us (GB/s) | B vs BF16 |
|---|---:|---:|---:|---:|---:|---:|
| q | 15.5 (270.3) | 130.6 (32.1) | 2636.3 (1.6) | 541.9 (7.7) | 63.7 | 0.12x |
| k | 14.1 (74.5) | 49.2 (21.3) | 777.2 (1.3) | 193.8 (5.4) | 23.4 | 0.12x |
| gate | 28.7 (438.7) | 296.6 (42.4) | 7720.7 (1.6) | 1449.4 (8.7) | 169.4 | 0.12x |
| down | 36.4 (345.7) | 317.5 (39.6) | 8352.9 (1.5) | 1707.6 (7.4) | 169.2 | 0.10x |

Projected 252-layer linear time (Kernel B): GEMV 323.2 ms + WHT 5.6 ms = 328.8 ms/tok -> 3.0 tok/s linear-only ceiling. Kernel A: 1658.3 ms GEMV.
BF16 dense linear (measured baselines): 43.0 ms/tok.


Artifacts: scripts/{audit97,gemv97.py,gemv97.cu,make_tables97}.py;
results/{audit97,wht97,gemv97}.jsonl + tables97.md. Extension sources in
scripts/gemv97.cu (HIP via torch cpp_extension, --offload-arch=gfx1201).
