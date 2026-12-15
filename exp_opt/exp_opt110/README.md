# exp110 — Phase 2N: zero-decode-cost >=11.45 dB Col256 codebooks (V2-L14-ICDF, V2-L15/L16-2DLUT-KM, V4-L16-KMeans4D) + B4/B8 BCD closure

ALL Markdown tables generated programmatically from `exp_opt110/results/*.jsonl` ONLY (scripts/make_tables110.py; asserts bestcfg==bench min, graph cfg==bestcfg, spills==0/priv==0, bit_error==0, graph maxdiff==0, strict parity).
`welq_sphere_v95.pt` UNCHANGED. No 252-matrix sweep.

## Verdict
- **Step 1 G_test**: V2-L16-2DLUT-KM **11.457 dB** (16.0 KB LUT, native HIP 1102.7 ms) meets the >=11.45 target;
  V2-L14-ICDF 11.466 dB (0.25 KB LUT, 379.4 ms); V2-L15-2DLUT-KM 11.391 (532.0 ms); V2-L14-2DLUT-KM 11.327;
  V4-L16-KMeans4D 11.349 (453.5 ms; **0.001 dB below the 11.35 Step-3 bar — borderline, checked anyway**);
  V4-L16-ICDF4 11.284 (451.1 ms; shows the V4 ceiling is state/LUT quantization, not ICDF vs KMeans).
  All runs: bit_error 0.0, re-encode words equal, decode-vs-torch maxdiff 0.0.
- **Step 2 Par-v5**: all 5 candidates parity strict PASS across SF0/SF2/LDS0/LDS1 (worst cos 0.9999998, worst
  rel_L2 7.8e-7 <=1e-5), graph-vs-eager maxdiff 0.0, spills 0, priv 0, VGPR 47-66. All candidates clear the
  speed gate (GateUp/Down >=250 GB/s, graph <=7.5 ms/36): V2-L14-ICDF GateUp 287.7 / Down 250.2 GB/s, graph
  7.35 ms/tok = 136.1 tok/s (Down GB/s tight: 0.2% margin; best LDS=0 — 0.25 KB LUT in L1/global beats LDS
  staging since the 256B copy+barrier costs more than the hit); V2-L16-2DLUT-KM 310.4/269.1, graph 7.14 ms =
  140.0 tok/s; V2-L15 309.6/267.2, 6.98 ms; V2-L14-KM 309.2/266.6, 7.21 ms; V4-L16-KMeans4D 329.7/271.9,
  6.66 ms = 150.2 tok/s (heated-clock rotating 2-pool ~96 MB graph timings). ~3.3-3.6x locked BF16 24.26 ms.
- **Step 3 micro-sweep (V2-L14-ICDF L1.gate & L1.q)**: B_bcd ∈ {1,4,8,16} gives IDENTICAL post-BCD points
  (per-tile ΔJ acceptance means batching is non-interfering; B16 fastest); P6 == P4a (extra passes revert/no-op
  under full-H pass J-guard); **mult=1.08 improves L1.gate +0.110 dB (0.640->0.750) and L1.q +0.038 dB
  (0.006->0.044)**. Locked recipe = P4a [0.45,0.20,0.08,0.03], B16, mult=1.08, Bld=1, cap=32.8%, rlim=33.5%.
- **Step 3 full 6-module (locked recipe)**:
  * **V2-L14-ICDF**: avg mean3 **+0.860 dB**, wins **4/6**, max RMS 32.97%, mean solve **16.6 s**, bit_error 0.0
    (L0.q -0.016, L1.q +0.044, L1.gate +0.750, L1.down +4.684, L21.v -0.375, L35.down +0.073) -> **quality PASS**.
  * **V2-L16-2DLUT-KM**: avg **+0.823 dB**, wins **4/6**, max RMS 33.01%, mean solve **23.1 s**, bit_error 0.0
    (L0.q -0.043, L1.q +0.015, L1.gate +0.696, L1.down +4.629, L21.v -0.419, L35.down +0.058) -> **quality PASS**.
  * V4-L16-KMeans4D: avg +0.690 dB, wins 2/6, mean solve 26.6 s, bit_error 0.0 -> **quality FAIL** (avg/wins).
- **Dual gate**: speed gate PASS for all; quality gate PASS for V2-L14-ICDF and V2-L16-2DLUT-KM ->
  **exp111 unlocked** (winning codebooks: V2-L14-ICDF 0.25KB LUT, 2.00630 bpw nominal budget; V2-L16-2DLUT-KM
  16KB LUT, exact 2.00630 bpw).

Tables:

### Step 1 — G_test & native HIP-Viterbi (4096x4096 seed123; beta sweep 0.65..1.15 step 0.05)

| codebook | SQNR dB | RMS % | beta* | LUT KB | HIP-Viterbi ms | bit_error | reencode words eq | pts maxdiff | decode conv maxdiff |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| V2-L14-ICDF | 11.466 | 26.713 | 1.0 | 0.25 | 379.4 | 0.0 | True | 0.0 | 0.0 |
| V2-L14-2DLUT-KM | 11.327 | 27.141 | 0.75 | 16.0 | 382.5 | 0.0 | True | 0.0 | 0.0 |
| V2-L15-2DLUT-KM | 11.391 | 26.945 | 0.7 | 16.0 | 532.0 | 0.0 | True | 0.0 | 0.0 |
| V2-L16-2DLUT-KM | 11.457 | 26.740 | 0.7 | 16.0 | 1102.7 | 0.0 | True | 0.0 | 0.0 |
| V4-L16-KMeans4D | 11.349 | 27.075 | 0.85 | 16.0 | 453.5 | 0.0 | True | 0.0 | 0.0 |
| V4-L16-ICDF4 | 11.284 | 27.278 | 1.0 | 0.25 | 451.1 | 0.0 | True | 0.0 | 0.0 |
- LUT sizes: lut2d_km=16.0 KB, lut4d_km=16.0 KB, icdf=0.25 KB (all <=16KB budget).
- Honest note: V2-L16-2DLUT-KM hits the >=11.45 dB target (11.457) at 16.0 KB LUT; V2-L14-ICDF 11.466 at 0.25 KB; V2-L15-2DLUT-KM 11.391; V4-L16-KMeans4D 11.349 (0.001 below the 11.35 Step-3 bar, borderline; checked anyway), V4-L16-ICDF4 11.284 (so V4 ceiling is state/LUT quantization, not just LUT size).

### Step 2 — Col256-Par-v5 parity, cold-cache best configs, resources, best-SK HIP-Graph

| variant | SF | pairs | worst cos | worst rel_L2 | pass strict (cos>=0.999999, rel<=1e-5) | pass gate |
|---|---:|---:|---:|---:|---|---|
| V2-L14-2DLUT-KM | 0 | 8 | 0.9999999 | 7.80e-07 | True | True |
| V2-L14-2DLUT-KM | 2 | 8 | 0.9999999 | 7.80e-07 | True | True |
| V2-L14-ICDF | 0 | 8 | 0.9999999 | 7.76e-07 | True | True |
| V2-L14-ICDF | 2 | 8 | 0.9999999 | 7.76e-07 | True | True |
| V2-L15-2DLUT-KM | 0 | 8 | 0.9999999 | 7.79e-07 | True | True |
| V2-L15-2DLUT-KM | 2 | 8 | 0.9999999 | 7.79e-07 | True | True |
| V2-L16-2DLUT-KM | 0 | 8 | 0.9999998 | 7.80e-07 | True | True |
| V2-L16-2DLUT-KM | 2 | 8 | 0.9999998 | 7.80e-07 | True | True |
| V4-L16-KMeans4D | 0 | 8 | 1.0000000 | 7.72e-07 | True | True |
| V4-L16-KMeans4D | 2 | 8 | 1.0000000 | 7.72e-07 | True | True |

| variant | shape | SK | W | sf | lds | core us | epi us | table us | GB/s | VGPRs | SGPRs | priv | spills | occ_est |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V2-L14-ICDF | QKV | 16 | 4 | 2 | 0 | 25.636920928955078 | 3.969619870185852 | 29.47211980819702 | 213.5 | 51 | 20 | 0 | 0 | 16 |
| V2-L14-ICDF | O | 16 | 8 | 0 | 0 | 19.12171959877014 | 3.9552199840545654 | 23.011319637298584 | 182.3 | 66 | 22 | 0 | 0 | 16 |
| V2-L14-ICDF | GateUp | 16 | 4 | 0 | 0 | 83.82920265197754 | 4.224820137023926 | 87.46600151062012 | 287.7 | 54 | 22 | 0 | 0 | 16 |
| V2-L14-ICDF | Down | 32 | 8 | 0 | 0 | 45.88180065155029 | 4.691219925880432 | 50.28984069824219 | 250.2 | 66 | 22 | 0 | 0 | 16 |
| V2-L14-2DLUT-KM | QKV | 8 | 8 | 0 | 1 | 24.83691930770874 | 3.621619939804077 | 28.412959575653076 | 221.4 | 66 | 20 | 0 | 0 | 16 |
| V2-L14-2DLUT-KM | O | 8 | 8 | 2 | 1 | 19.035279750823975 | 3.6160099506378174 | 22.465720176696777 | 186.7 | 66 | 19 | 0 | 0 | 16 |
| V2-L14-2DLUT-KM | GateUp | 4 | 8 | 0 | 1 | 78.22115898132324 | 3.5968199372291565 | 81.38755798339844 | 309.2 | 66 | 20 | 0 | 0 | 16 |
| V2-L14-2DLUT-KM | Down | 16 | 8 | 0 | 1 | 43.209800720214844 | 3.9520099759101868 | 47.196998596191406 | 266.6 | 66 | 20 | 0 | 0 | 16 |
| V2-L15-2DLUT-KM | QKV | 8 | 8 | 0 | 1 | 25.024120807647705 | 3.624419867992401 | 28.4145188331604 | 221.4 | 66 | 20 | 0 | 0 | 16 |
| V2-L15-2DLUT-KM | O | 8 | 8 | 0 | 1 | 19.056119918823242 | 3.6040198802948 | 22.523319721221924 | 186.2 | 66 | 20 | 0 | 0 | 16 |
| V2-L15-2DLUT-KM | GateUp | 4 | 8 | 0 | 1 | 78.31235885620117 | 3.606410026550293 | 81.28999710083008 | 309.6 | 66 | 20 | 0 | 0 | 16 |
| V2-L15-2DLUT-KM | Down | 16 | 8 | 0 | 1 | 43.40023994445801 | 3.945220112800598 | 47.086639404296875 | 267.2 | 66 | 20 | 0 | 0 | 16 |
| V2-L16-2DLUT-KM | QKV | 8 | 8 | 0 | 1 | 24.78571891784668 | 3.6152198910713196 | 28.297719955444336 | 222.3 | 66 | 20 | 0 | 0 | 16 |
| V2-L16-2DLUT-KM | O | 8 | 8 | 0 | 1 | 18.936079740524292 | 3.5920098423957825 | 22.406480312347412 | 187.2 | 66 | 20 | 0 | 0 | 16 |
| V2-L16-2DLUT-KM | GateUp | 4 | 8 | 0 | 1 | 77.9283618927002 | 3.6056101322174072 | 81.06599807739258 | 310.4 | 66 | 20 | 0 | 0 | 16 |
| V2-L16-2DLUT-KM | Down | 16 | 8 | 0 | 1 | 42.97619819641113 | 4.0000200271606445 | 46.758599281311035 | 269.1 | 66 | 20 | 0 | 0 | 16 |
| V4-L16-KMeans4D | QKV | 8 | 8 | 0 | 0 | 23.8864803314209 | 3.6872199177742004 | 27.636919021606445 | 227.6 | 66 | 22 | 0 | 0 | 16 |
| V4-L16-KMeans4D | O | 16 | 8 | 0 | 0 | 17.42408037185669 | 3.9712199568748474 | 21.462481021881104 | 195.4 | 66 | 22 | 0 | 0 | 16 |
| V4-L16-KMeans4D | GateUp | 16 | 4 | 2 | 0 | 71.84515953063965 | 4.218820035457611 | 76.32676124572754 | 329.7 | 47 | 20 | 0 | 0 | 16 |
| V4-L16-KMeans4D | Down | 32 | 8 | 0 | 0 | 41.65775775909424 | 4.723219871520996 | 46.27699851989746 | 271.9 | 66 | 22 | 0 | 0 | 16 |
- assertions: bestcfg == min over parity-passing bench rows (Δ<=0.05us); graph cfgs == kernel bestcfg; all spills==0, priv==0: PASS.

| variant | shape | SK1 us/GBs | SK2 | SK4 | SK8 | SK16 | SK32 |
|---|---|---:|---:|---:|---:|---:|---:|
| V2-L14-ICDF | QKV | 49.2/128 | 41.2/153 | 31.2/202 | 29.6/212 | 29.5/214 | 30.0/210 |
| V2-L14-ICDF | O | 50.3/83 | 30.8/136 | 24.5/171 | 23.1/182 | 23.0/182 | 23.3/180 |
| V2-L14-ICDF | GateUp | 99.7/252 | 93.6/269 | 90.2/279 | 89.1/282 | 87.5/288 | 89.1/282 |
| V2-L14-ICDF | Down | 144.8/87 | 78.3/161 | 59.3/212 | 53.5/235 | 50.7/248 | 50.3/250 |
| V2-L14-2DLUT-KM | QKV | 50.0/126 | 38.7/162 | 29.4/214 | 28.4/221 | 29.3/214 | 33.2/190 |
| V2-L14-2DLUT-KM | O | 51.6/81 | 31.9/131 | 24.0/175 | 22.5/187 | 23.0/182 | 24.9/168 |
| V2-L14-2DLUT-KM | GateUp | 88.3/285 | 85.4/295 | 81.4/309 | 84.0/300 | 96.2/262 | 102.0/247 |
| V2-L14-2DLUT-KM | Down | 147.8/85 | 81.1/155 | 55.7/226 | 49.1/256 | 47.2/267 | 49.1/256 |
| V2-L15-2DLUT-KM | QKV | 50.2/125 | 38.7/162 | 29.1/216 | 28.4/221 | 29.6/212 | 33.2/189 |
| V2-L15-2DLUT-KM | O | 51.5/81 | 31.8/132 | 24.0/175 | 22.5/186 | 23.0/182 | 25.0/168 |
| V2-L15-2DLUT-KM | GateUp | 88.8/283 | 85.5/294 | 81.3/310 | 84.6/297 | 93.2/270 | 102.8/245 |
| V2-L15-2DLUT-KM | Down | 147.6/85 | 80.6/156 | 55.5/227 | 49.5/254 | 47.1/267 | 49.4/255 |
| V2-L16-2DLUT-KM | QKV | 50.2/125 | 38.9/162 | 29.3/215 | 28.3/222 | 29.2/216 | 33.2/190 |
| V2-L16-2DLUT-KM | O | 51.5/81 | 32.0/131 | 23.9/176 | 22.4/187 | 23.0/182 | 25.0/168 |
| V2-L16-2DLUT-KM | GateUp | 88.1/286 | 85.0/296 | 81.1/310 | 84.3/299 | 93.4/269 | 102.2/246 |
| V2-L16-2DLUT-KM | Down | 148.0/85 | 81.7/154 | 55.8/226 | 49.2/256 | 46.8/269 | 49.2/256 |
| V4-L16-KMeans4D | QKV | 47.9/131 | 38.4/164 | 29.1/216 | 27.6/228 | 27.6/228 | 30.1/209 |
| V4-L16-KMeans4D | O | 49.3/85 | 30.3/138 | 23.2/181 | 21.7/193 | 21.5/195 | 22.1/190 |
| V4-L16-KMeans4D | GateUp | 88.4/285 | 83.4/302 | 79.7/316 | 78.4/321 | 76.3/330 | 79.2/318 |
| V4-L16-KMeans4D | Down | 141.2/89 | 77.0/164 | 55.0/229 | 48.8/258 | 46.4/271 | 46.3/272 |

| variant | gemv ms (36x table sum) | pre ms | total ms/tok | tok/s | graph us/layer | graph ms/36 | graph tok/s | graph rel maxdiff | GateUp GB/s | Down GB/s | speed gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| V2-L14-ICDF | 6.85 | 0.67 | 7.52 | 133.0 | 204.0 | 7.35 | 136.1 | 0.0 | 287.7 | 250.2 | PASS |
| V2-L14-2DLUT-KM | 6.46 | 0.67 | 7.13 | 140.2 | 200.1 | 7.21 | 138.8 | 0.0 | 309.2 | 266.6 | PASS |
| V2-L15-2DLUT-KM | 6.46 | 0.67 | 7.13 | 140.3 | 193.9 | 6.98 | 143.2 | 0.0 | 309.6 | 267.2 | PASS |
| V2-L16-2DLUT-KM | 6.43 | 0.67 | 7.1 | 140.9 | 198.4 | 7.14 | 140.0 | 0.0 | 310.4 | 269.1 | PASS |
| V4-L16-KMeans4D | 6.18 | 0.67 | 6.85 | 145.9 | 185.0 | 6.66 | 150.2 | 0.0 | 329.7 | 271.9 | PASS |
- BF16 measured standalone projections fused: 22.39 ms/tok; locked 252-matrix BF16 ref 24.26 ms/tok. All graph timings heated-clock rotating 2-pool (~96MB) captures with 4 pre-WHT(pre4)+4 GEMV+epi per layer; parity assertions PASS.

### Step 3 — B4/B8 micro-sweep (V2-L14-ICDF, L1.gate & L1.q) + full 6-module locked-recipe runs

| module | run | B_bcd | passes | mult | iter0 -> post mean3 | dWT2 | dC4 | dOOD3 | RMS % | BCD_s | solve_s | bit_error |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L1.gate | ICDF_P4a_B16 | 16 | P4a | 1.04 | -1.145 -> +0.640 | +0.75 | +0.47 | +0.69 | 30.40 | 7.3 | 33.8 | 0.0e+00 |
| L1.gate | ICDF_P4a_B8 | 8 | P4a | 1.04 | -1.145 -> +0.640 | +0.75 | +0.47 | +0.69 | 30.40 | 2.3 | 10.2 | 0.0e+00 |
| L1.gate | ICDF_P4a_B4 | 4 | P4a | 1.04 | -1.145 -> +0.640 | +0.75 | +0.47 | +0.69 | 30.40 | 3.1 | 10.7 | 0.0e+00 |
| L1.gate | ICDF_P4a_B1 | 1 | P4a | 1.04 | -1.145 -> +0.640 | +0.75 | +0.47 | +0.69 | 30.40 | 8.5 | 16.3 | 0.0e+00 |
| L1.q | ICDF_P4a_B16 | 16 | P4a | 1.04 | -0.134 -> +0.006 | +0.09 | -0.08 | +0.01 | 31.40 | 0.6 | 5.7 | 0.0e+00 |
| L1.q | ICDF_P4a_B8 | 8 | P4a | 1.04 | -0.134 -> +0.006 | +0.09 | -0.08 | +0.01 | 31.40 | 0.7 | 5.8 | 0.0e+00 |
| L1.q | ICDF_P4a_B4 | 4 | P4a | 1.04 | -0.134 -> +0.006 | +0.09 | -0.08 | +0.01 | 31.40 | 1.1 | 6.2 | 0.0e+00 |
| L1.q | ICDF_P4a_B1 | 1 | P4a | 1.04 | -0.134 -> +0.006 | +0.09 | -0.08 | +0.01 | 31.40 | 3.6 | 8.6 | 0.0e+00 |
| L1.gate | ICDF_P4a_B16_m108 | 16 | P4a | 1.08 | -0.967 -> +0.750 | +0.87 | +0.58 | +0.80 | 30.43 | 7.3 | 15.4 | 0.0e+00 |
| L1.gate | ICDF_P6_B16 | 16 | P6 | 1.04 | -1.145 -> +0.640 | +0.75 | +0.47 | +0.69 | 30.40 | 11.0 | 18.7 | 0.0e+00 |
| L1.gate | ICDF_P6_B8 | 8 | P6 | 1.04 | -1.145 -> +0.640 | +0.75 | +0.47 | +0.69 | 30.40 | 2.3 | 10.0 | 0.0e+00 |
| L1.q | ICDF_P4a_B16_m108 | 16 | P4a | 1.08 | -0.075 -> +0.044 | +0.12 | -0.05 | +0.05 | 31.45 | 0.6 | 5.6 | 0.0e+00 |
| L1.q | ICDF_P6_B16 | 16 | P6 | 1.04 | -0.134 -> +0.006 | +0.09 | -0.08 | +0.01 | 31.40 | 0.6 | 5.6 | 0.0e+00 |
| L1.q | ICDF_P6_B8 | 8 | P6 | 1.04 | -0.134 -> +0.006 | +0.09 | -0.08 | +0.01 | 31.40 | 0.7 | 5.8 | 0.0e+00 |
- Micro-sweep findings: B_bcd ∈ {1,4,8,16} yields identical post-BCD points on both L1.gate and L1.q (per-tile ΔJ acceptance makes batching non-interfering; quality identical across B); P6 equals P4a (extra passes revert/no-op under the full-H pass J-guard); **mult=1.08 improves L1.gate +0.110 dB and L1.q +0.038 dB** at identical RMS class. Locked recipe = P4a [0.45,0.20,0.08,0.03], B16, mult=1.08, Bld=1, cap=32.8%, rlim=33.5%.

| codebook | module | v95 ref mean3 | iter0 -> post mean3 | dWT2 | dC4 | dOOD3 | RMS % | iter0_s | BCD_s | solve_s | bit_error |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V2-L14-ICDF | L0.q | -0.19 | -0.102 -> -0.016 | +0.23 | -0.16 | -0.12 | 30.68 | 1.9 | 0.6 | 6.2 | 0.0e+00 |
| V2-L14-ICDF | L1.q | -0.03 | -0.075 -> +0.044 | +0.12 | -0.05 | +0.05 | 31.45 | 1.7 | 0.6 | 5.7 | 0.0e+00 |
| V2-L14-ICDF | L1.gate | +1.19 | -0.967 -> +0.750 | +0.87 | +0.58 | +0.80 | 30.43 | 2.4 | 7.3 | 14.9 | 0.0e+00 |
| V2-L14-ICDF | L1.down | +4.44 | +4.515 -> +4.684 | +4.46 | +4.83 | +4.77 | 32.97 | 21.9 | 2.5 | 42.3 | 0.0e+00 |
| V2-L14-ICDF | L21.v | -0.39 | -0.381 -> -0.375 | -0.51 | -0.34 | -0.27 | 28.73 | 1.7 | 0.2 | 4.2 | 0.0e+00 |
| V2-L14-ICDF | L35.down | +0.05 | +0.073 -> +0.073 | +0.24 | -0.08 | +0.06 | 30.84 | 5.5 | 2.5 | 26.1 | 0.0e+00 |
| V4-L16-KMeans4D | L0.q | -0.19 | -0.225 -> -0.151 | +0.09 | -0.29 | -0.26 | 31.16 | 3.3 | 0.7 | 9.3 | 0.0e+00 |
| V4-L16-KMeans4D | L1.q | -0.03 | -0.173 -> -0.077 | +0.01 | -0.17 | -0.07 | 31.96 | 3.2 | 0.7 | 9.2 | 0.0e+00 |
| V4-L16-KMeans4D | L1.gate | +1.19 | -0.981 -> +0.640 | +0.76 | +0.48 | +0.68 | 30.93 | 3.7 | 8.0 | 19.1 | 0.0e+00 |
| V4-L16-KMeans4D | L1.down | +4.44 | +4.179 -> +4.338 | +4.12 | +4.47 | +4.42 | 32.47 | 50.9 | 2.9 | 77.6 | 0.0e+00 |
| V4-L16-KMeans4D | L21.v | -0.39 | -0.555 -> -0.551 | -0.69 | -0.51 | -0.46 | 29.19 | 3.3 | 0.2 | 8.0 | 0.0e+00 |
| V4-L16-KMeans4D | L35.down | +0.05 | -0.062 -> -0.062 | +0.10 | -0.21 | -0.07 | 31.37 | 10.0 | 2.9 | 36.7 | 0.0e+00 |
| V2-L16-2DLUT-KM | L0.q | -0.19 | -0.142 -> -0.043 | +0.20 | -0.18 | -0.15 | 30.69 | 2.6 | 1.2 | 8.3 | 0.0e+00 |
| V2-L16-2DLUT-KM | L1.q | -0.03 | -0.108 -> +0.015 | +0.10 | -0.08 | +0.02 | 31.47 | 2.5 | 1.2 | 8.1 | 0.0e+00 |
| V2-L16-2DLUT-KM | L1.gate | +1.19 | -1.085 -> +0.696 | +0.81 | +0.53 | +0.75 | 30.45 | 5.0 | 15.6 | 29.2 | 0.0e+00 |
| V2-L16-2DLUT-KM | L1.down | +4.44 | +4.437 -> +4.629 | +4.40 | +4.78 | +4.71 | 33.01 | 30.1 | 4.5 | 54.7 | 0.0e+00 |
| V2-L16-2DLUT-KM | L21.v | -0.39 | -0.426 -> -0.419 | -0.54 | -0.37 | -0.34 | 28.73 | 2.5 | 0.3 | 6.3 | 0.0e+00 |
| V2-L16-2DLUT-KM | L35.down | +0.05 | +0.058 -> +0.058 | +0.22 | -0.10 | +0.05 | 30.84 | 7.6 | 4.5 | 32.3 | 0.0e+00 |

| codebook | modules | avg mean3 dB | wins | max RMS % | mean iter0_s | mean BCD_s | mean solve_s | max bit_error | quality gate (avg>=0.75, wins>=3, RMS<=33.5%, solve<=30s or <=45s if avg>=0.82, biterr==0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| V2-L14-ICDF | 6 | +0.860 | 4/6 | 32.97 | 5.8 | 2.3 | 16.6 | 0.0e+00 | PASS |
| V4-L16-KMeans4D | 6 | +0.690 | 2/6 | 32.47 | 12.4 | 2.6 | 26.6 | 0.0e+00 | FAIL |
| V2-L16-2DLUT-KM | 6 | +0.823 | 4/6 | 33.01 | 8.4 | 4.5 | 23.1 | 0.0e+00 | PASS |
- v95 reference 6-module avg mean3 = +0.847 dB (refs110.jsonl, source exp101).
- DUAL GATE V2-L14-ICDF: speed=PASS + quality=PASS -> UNLOCK exp111.
- DUAL GATE V2-L16-2DLUT-KM: speed=PASS + quality=PASS -> UNLOCK exp111.
- DUAL GATE V4-L16-KMeans4D: speed=PASS + quality=FAIL -> no unlock.

Artifacts: scripts/{codebooks110,enc110.cu,gtest110,kernel110,graph110,quant110,runner110,make_tables110}.py;
results/{gtest110,kernel110,audit110,graph110,step3_110,refs110}.jsonl + tables110.md.
Implementation notes: V2 L=11/12 multi-state (2/4 states per thread) fwd-snapshot + SEG=8 segment-bwd nibble-bp kernel
(transposed fp16 emit T[b*S+s], padded LDS bank-conflict-free, 200MB chunked snapshots); V4 L=8,k=8 single-pass LDS-bp
256-thread kernel (byte-aligned window W=sp|(s<<8)); Par-v5 ICDF path reads 64xuint32 (128 fp16 magnitudes) with sign XOR,
2x4 LUT pointers; per-256-row-tile summed-dJ acceptance + full-H pass guard; rlim hard 33.5%, cap 32.8%, mult=1.08.
