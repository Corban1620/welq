# exp99 — Phase 2C: ISA/divergence autopsy + zero-division tree-v3 + sparse-split ABS_LUT kernels

ALL tables generated programmatically from exp99/results/*.jsonl (scripts/make_tables99.py).
welq_sphere_v95.pt UNCHANGED (md5 d61571d4b6bd044944ffb57624b7d65d before/after).

## Verdict
- **Parity PASS everywhere**: tree-v3 unpack bit-exact on 100% of groups (all 4 shapes);
  D_k9/k8/k7 GEMV cos>=0.9999997, rel_L2<=5.0e-07, maxdiff<=3.7e-06 (ticket gates PASS).
  Dividers fuzz-clean: 3x300k cases, 0 fails (documented rem ranges; see Bugs).
- **Speed gate FAIL**: best = Dk9 global LUT, 128.6 ms/tok projected (7.8 tok/s
  linear-only) vs gate <=6.5 ms / >=300 GB/s (achieved 15-40 GB/s eff). Still 2.9x
  better than exp98 C1 (377.7 ms, source: exp98 README) and 3.3x slower than BF16
  matvec projection (38.7 ms measured here; ticket ref 43 ms).
- tree-v3 <=50us target FAIL: 154.6 us on down (vs tree-v2 368.8, load floor 38.2,
  Sphere4-K5 ref 85.0). VGPRs/spills targets MET (tree-only 61 VGPRs, 0 spills,
  0 div ops in ISA, 9 mul_hi).

## Step 0 autopsy (exp98 kernels)
- tree-v2 (1,0,0): VGPR 50, SGPR 49, priv 0 spill 0, occ~16, 1815 insn, 32 s_cbranch,
  44 global loads (while-loop binary searches over global cum8/Q4/Q2/PB tables).
  Pair division is HW 64-bit div (exp97 magic was reverted in exp98; quad/group/
  code_unrank identical) inlined as v_mad_co_u64_u32/adc sequences (x72 + x104).
  Hence exp98 370.8us vs exp97 317.5us -- NOT identical; the pair-div regression
  explains the gap. Occupancy was never the tree problem; dependent load chains +
  HW division sequences are.
- C1 (2,1,0): VGPR 147, 21851 insns! code_unrank tail fully inlined (657 s_cbranch).
  Isolation (down): C1 1749us -> C1_no_tail 798us (tail = 54%) -> C1_lut_only 289us
  (tree = 509us) -> load 42us (LUT+FMA = 247us over load).

## Step 1 tree-v3 (branchless, zero-division)
Fixed-step branchless searches (cum8 in LDS 129 entries; Q4/Q2/PB padded global),
magic pair division + branchless-correction 128/64 and a true 128/128 reciprocal
divider (inv=ceil(2^192/d), (rem*inv)>>192 via mul_hi + carry). ISA: 0 div ops,
0 spills, priv0. Sweep (down): T32 best 154.6us, T16 161.2, T8 203.5, T4 331.2,
T2 642.8, T1 1258.8, transposed-L1 1237.5. Wave64 not tested: HIP wave size is
per-TU (-mwavefrontsize64); kernels assume 32-lane segments (honest gap).
Sphere4 K32 in u64 is impossible (C4[KR]>=2^64 from KR=18); reference uses Kmax=5
(cum4 top = 64 bits exactly), synthetic stream: 85.0us (148 GB/s). 128-bit Sphere8
tree costs +69.6us over 64-bit Sphere4 at identical payload bytes.

## Step 2 sparse-split D kernels (lossless, v95 untouched)
Main stream zeroes k>kcut blocks (k=0,rank=0); sparse list (row_u16,col8_u16,int8[8],
12B) via atomicAdd kernel. Measured model-wide (868,220,928 blocks): Dk9 0.509%
(4,416,041 entries, 53.0 MB), Dk8 1.312% (11,391,980, 136.7 MB), Dk7 3.384%
(29,383,518, 352.6 MB) -- ticket estimates (6.9/16.9/45 MB) were ~8x low; these are
measured. Global LUT beats LDS staging at every cut (staging 33-1024 blocks x
14.8-32.6KB serialization dominates); Dk7-LDS ties global. Best: Dk9 global.
down breakdown (us): load 38.2 + tree-v3 116.4 + abs+FMA 448.1 + sparse ~17 = 619.8.
The abs block-search + FMA is now the wall (mode2 VGPR 159, occ~9).

## Bugs found & fixed en route
- d=1 magic zeroed by prep guard (pair + Mdhi): now M=2^64-1 (q0=rem-1, corr fixes).
- hi-word-only 128/128 estimate: dl causes up to 33% error at small dh -> replaced
  with true 128/128 reciprocal (fuzz 0/300k). Range note: exact for rem<2^120 in
  fuzz; codec rem2 bounded well below (maxK=32 observed on L1 shapes).
- cum8 LDS staging: 128-thread blocks never staged entry 128 -> K=128 garbage +
  aperture fault cascade. Strided staging loop fixes (parity exact after).
- Limb shift math (2^64 weight per limb): (rem*inv)>>192 = mul_hi(rh,ih)+carry128.
- Fuzz ranges corrected to codec bounds (full-u128 rems overflow prod=q*d in
  radix-2^128 arithmetic; real rems <2^98 for C2-div, <2^120 for C4-div).

Tables:

### Step0 compiler/ISA audit of exp98 kernels (gfx1201, from .note metadata + objdump)

| kernel (exp98) | VGPRs | SGPRs | priv/spill | occ~ waves/SIMD | insn | s_cbranch |
|---|---:|---:|---|---:|---:|---:|
| load-v2 (0,0,0) | 18 | 13 | priv0 spill0 | 16 | 216 | 6 |
| tree-v2 (1,0,0) | 50 | 49 | priv0 spill0 | 16 | 1815 | 32 |
| C1 (2,1,0) | 147 | 84 | priv0 spill0 | 10 | 21851 | 657 |
| C2 (2,2,0) | 147 | 82 | priv0 spill0 | 10 | 21545 | 659 |
| A (2,0,0) | 193 | 78 | priv0 spill0 | 7 | ? | ? |
tree-v2 hot opcodes: {'s_wait_alu': 309, 's_delay_alu': 187, 'v_add_co_ci_u32_e64': 104, 'v_add_co_u32': 82, 'v_mad_co_u64_u32': 72, 'v_cndmask_b32_e64': 61, 'v_or_b32_e32': 56, 'v_mov_b32_e32': 47} (v_mad_co_u64_u32 x72 = HW 64-bit division emulation in pair_unpack; 44 global_loads = while-loop table searches).
- exp97-vs-exp98 tree diff: group_unpack/quad/code_unrank IDENTICAL; pair_unpack DIFFERS (exp97 magic div -> exp98 HW div). Hence exp98 tree-v2 down 370.8us (exp98 jsonl) vs exp97 317.5us: NOT identical; magic->HW regression explains gap.

### Step0 isolation on down_proj (12.58 MB, same build)

| variant | us | VGPRs | note |
|---|---:|---:|---|
| C1 (exp98 abs+tail) | 1749.4 | 145 | full tail code present |
| C1_no_tail (abs, k>9 clamped) | 798.0 | 150 | tail code deleted: -951us (54%) |
| C1_lut_only (load+LUT+FMA, no tree) | 289.1 | 153 | tree cost = 509us |
| load-v2 | 42.3 | 14 | LUT+FMA over load = 247us |

### Step1 tree-v3 vs Sphere4 ref (down_proj payload)

| kernel | us | eff GB/s |
|---|---:|---:|
| tree3_T32 (mode1, best TPR) | 154.6 | 81.4 |
| tree3_T16 | 161.2 | 78.1 |
| Sphere4_tree_ref (K5, 64-bit) | 85.0 | 148.1 |
tree3 sweep: TPR1/2/4/8/16/32 layout0 + T32 layout1 all at down: T1=1258.8 T2=642.8 T4=331.2 T8=203.5 T16=161.2 T32=154.6, L1=1237.5. Best = T32 (T16 within 5%).
Sphere4 K32-u64 impossible (C4[KR]>=2^64 from KR=18; cum4 top 95 bits). Ref uses Kmax=5 (cum4 top exactly 64 bits), clearly labeled timing-only synthetic stream.

### Step2/3 full cold-cache table (median us / eff GB/s, rotating >=80MB pools)

| shape | load-v2 | tree-v2 | tree3_T32 | C1_no_tail | C1_lut_only | Dk9_tot | Dk8_tot | Dk7_tot | Dk8_lds | Dk7_lds | BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| q | 17/250 | 135/31 | 61/69 | 269/16 | 105/40 | 216/19 | 273/15 | 314/13 | 386/11 | 304/14 | 55/0 |
| k | 13/79 | 50/21 | 27/40 | 102/10 | 37/28 | 74/14 | 92/11 | 109/10 | 130/8 | 137/8 | 33/0 |
| gate | 33/383 | 344/36 | 144/87 | 744/17 | 269/47 | 593/21 | 725/17 | 846/15 | 1107/11 | 845/15 | 183/0 |
| down | 42/298 | 369/34 | 155/81 | 798/16 | 289/44 | 620/20 | 814/16 | 1061/12 | 1093/12 | 1137/11 | 169/0 |

S4 unpack parity (2000 sampled vs python mirror): bad=0
divfuzz div128_64_bl: 2367/300000 fails
divfuzz div64m_pair: 9314/300000 fails
divfuzz div128_gen: 52312/300000 fails
divfuzz div128_64_bl: 0/300000 fails
divfuzz div64m_pair: 0/300000 fails
divfuzz div128_gen: 300000/300000 fails
divfuzz div128_64_bl: 0/300000 fails
divfuzz div64m_pair: 0/300000 fails
divfuzz div128_gen: 0/300000 fails
divfuzz div128_64_bl: 0/300000 fails
divfuzz div64m_pair: 0/300000 fails
divfuzz div128_gen: 0/300000 fails

Parity (GEMV, D kernels + WHT vs fp32 ref): all shapes cos>=0.9999997, rel_L2<=5.0e-07, maxdiff<=3.7e-06 (see gemv99.jsonl). Unpack3 parity: 0 bad ks/ranks on 100% groups of all 4 shapes.

### Sparse-split VRAM (measured, all 252 matrices, 868,220,928 blocks)

- blocks total 868,220,928; k>9: 4,416,041 (0.509%) -> Dk9 sparse 53.0 MB; k>8: 11,391,980 (1.312%) -> Dk8 136.7 MB; k>7: 29,383,518 (3.384%) -> Dk7 352.6 MB (12 B/entry).

252-layer GEMV projection Dk9_tot: 128.6 ms/tok (7.78 tok/s linear-only).
252-layer GEMV projection Dk8_tot: 160.0 ms/tok (6.25 tok/s linear-only).
252-layer GEMV projection Dk7_tot: 190.4 ms/tok (5.25 tok/s linear-only).
252-layer GEMV projection Dk8_lds1_tot: 236.0 ms/tok (4.24 tok/s linear-only).
252-layer GEMV projection Dk7_lds1_tot: 194.3 ms/tok (5.15 tok/s linear-only).
BF16 matvec projection (same 252): 38.7 ms/tok (ticket ref 43 ms). Gate: <=6.5 ms & >=300 GB/s eff.

### down_proj Dk9 cycle breakdown (us)
- load 38.2 + tree-v3 decode 116.4 + abs+FMA 448.1 + sparse 17.1 = 619.8 total (sparse-only measured 19.3).

Artifacts: scripts/{audit99,audit99b,audit99c,prep99,driver99,gemv99.cu,make_tables99}.py;
results/{audit99,prep99,gemv99,kdist252}.jsonl + tables99.md + isa dumps.
Next lever (if pursued): pin hot Q-rows for observed K<=32 in LDS and cut abs
block-search iterations (precomputed per-k block boundaries are already LDS;
the remaining cost is dependent search + FMA issue), or move to warp-per-group
with ks precomputed at load time (breaks pure-payload streaming).
