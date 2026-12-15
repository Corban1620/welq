### Step 0 — forensic root-cause fixes

| lane-test mode | name | match | bad lanes | out_head |
|---|---|---|---|---|
| 0 | ternary_builtin_lane | False | [1] | [0, 0, 2, 3, 4] |
| 1 | ternary_builtin_mul4 | False | [1] | [0, 0, 2, 3, 4] |
| 2 | inline_asm_ternary | False | [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31] | [0, 2, 3, 4, 5] |
| 3 | unconditional_then_select | True | [] | [0, 1, 2, 3, 4] |
| 5 | ternary_srcplus1 | False | [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31] | [0, 0, 3, 4, 5] |
| 6 | unconditional_threadidx | True | [] | [0, 1, 2, 3, 4] |
- Fix: `unconditional_then_select` — evaluate `__builtin_amdgcn_ds_bpermute(((lane-1)&31)<<2, seg)` unconditionally into a register, then select `(lane==0)?0u:res`; the ternary form compiles to a predicated source (lane 1 reads lane 0 masked 0).

| 2DLUT/ICDF subset diag | beta | SQNR dB (1024 tiles) |
|---|---:|---:|
| nh106_lut2d_L10 | 0.65 | 11.194 |
| nh106_lut2d_L10 | 0.7 | 11.302 |
| nh106_lut2d_L10 | 0.8 | 11.253 |
| nh106_lut2d_L10 | 0.85 | 11.138 |
| nh106_lut2d_L10 | 1.0 | 10.602 |
| nh106_lut2d_L10 | 1.15 | 9.943 |
| ICDF128_L10 | 0.7 | 10.186 |
| ICDF128_L10 | 0.85 | 11.171 |
| ICDF128_L10 | 1.0 | 11.465 |
| ICDF128_L10 | 1.0402 | 11.463 |
- Hash4D encoder determinism: reencode_identical=True diff_rows/64=0 hip_cost=162.6421 torch_cost=162.6421 words_equal=True (8/8 tiles) max_pt_diff=0.0.
- Torch→HIP re-encode: maxdiff=0.0 diff_tiles=0.
- Row-mixed decoded vectors: v4_hash 50%=0.798, v4_hash 16rows=0.833, v2_2dlut 16rows=0.973 — mixing rows of two 256-row codeword paths breaks re-encode; exp108 per-row BCD acceptance on L1 gate produced the 1.279 biterr. exp109 quant109 uses per-256-row-tile summed-ΔJ acceptance + pass J-guard.

| exp108 baseline row | variant | median_us/layer | ms/36 |
|---|---|---:|---:|
| hipgraph | 2DLUTH-L0 | 350.1 | 12.6 |
| rawstream | 2DLUTH-L0 | 274.1 | 9.87 |
| hipgraph | ALU | 646.4 | 23.27 |
| rawstream | ALU | 363.9 | 13.1 |
| hipgraph | Hash4D-L0 | 274.6 | 9.89 |
| rawstream | Hash4D-L0 | 248.3 | 8.94 |

### Step 1 — G_test bake-off (4096x4096 seed123, native gfx1201 HIP-Viterbi)

| config | SQNR dB | RMS % | beta* | LUT KB | HIP-Viterbi ms | bit_error | reencode words eq | reencode pts maxdiff |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| V4-L15-KMeans4D | 11.228 | 27.453 | 0.85 | 16.0 | 206.7 | 0.0 | True | 0.0 |
| V2-L14-2DLUTH-Strat | 11.316 | 27.178 | 1.05 | 16.0 | 382.3 | 0.0 | True | 0.0 |
| V2-L14-ICDF | 11.466 | 26.713 | 1.0 | 0.5 | 382.7 | 0.0 | True | 0.0 |
- LUT sizes: lut4d_km=16.0 KB, lut2d_strat=16.0 KB, icdf=0.25 KB.
- Fast V4 kernel vs old var=7: words_equal_noweight=True, words_equal_weighted=True (bit-exact).
- Honest note: both 16KB codebooks fall short of the >11.40 dB step target (V4-L15-KMeans4D 11.228, V2-L14-2DLUTH-Strat 11.316); the 0.5KB ICDF control hits 11.466 at L=10 but a 64-level 2D grid/kmeans 2D LUT carries 64 mag levels per coord vs ICDF 128. V4 native HIP time 206.7ms meets the <=500ms target; V2 382.3ms uses the exp104-style snapshot kernel. All bit_error==0.0.

### Step 2 — Col256-Par-v5 kernels

| pre-WHT N | pre2 us | pre3 us | pre4 us | maxdiff pre4 vs pre2 | maxdiff pre4 vs pre3 |
|---:|---:|---:|---:|---:|---:|
| 4096 | 5.94 | 5.17 | 4.5 | 0.0 | 0.0 |
| 12288 | 5.14 | 5.19 | 4.49 | 0.0 | 0.0 |

| variant | MODE | SF | pairs | worst cos | worst rel_L2 | pass_all |
|---|---:|---:|---:|---:|---:|---|
| 2DLUTH-Strat | 0 | 0 | 8 | 0.9999999 | 7.85e-07 | True |
| 2DLUTH-Strat | 0 | 2 | 8 | 0.9999999 | 7.85e-07 | True |
| 2DLUTH-Strat | 1 | 0 | 8 | 0.9999998 | 2.09e-04 | False |
| 2DLUTH-Strat | 1 | 2 | 8 | 0.9999998 | 2.09e-04 | False |
| 2DLUTH-Strat | 2 | 0 | 8 | 0.9999998 | 1.02e-05 | True |
| 2DLUTH-Strat | 2 | 2 | 8 | 0.9999998 | 1.02e-05 | True |
| KMeans4D | 0 | 0 | 8 | 0.9999996 | 7.86e-07 | True |
| KMeans4D | 0 | 2 | 8 | 0.9999996 | 7.86e-07 | True |
| KMeans4D | 1 | 0 | 8 | 0.9999999 | 2.07e-04 | False |
| KMeans4D | 1 | 2 | 8 | 0.9999999 | 2.07e-04 | False |
| KMeans4D | 2 | 0 | 8 | 0.9999996 | 1.01e-05 | True |
| KMeans4D | 2 | 2 | 8 | 0.9999996 | 1.01e-05 | True |
- MODE0 = scalar fp32 fma; MODE1 = column-pair fdot2 single-fp16-x (rel 2.08e-4 > 2e-4 bar: not shipped); MODE2 = column-pair fdot2 hi/lo x split (rel 1.0e-5, PASS). SF2 fixed ds_bpermute is bit-identical-class to SF0.

- assertion: bestcfg table_us equals min over parity-passing bench rows (Δ<=0.05us) and graph109 cfgs match kernel109 bestcfg: PASS.

| variant | shape | best SK | W | mode | sf | lds | core us | epi us | table us | GB/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2DLUTH-Strat | Down | 16 | 8 | 0 | 0 | 1 | 43.39059829711914 | 3.940019905567169 | 47.26424217224121 | 266.2 |
| 2DLUTH-Strat | GateUp | 4 | 8 | 0 | 0 | 1 | 78.51555824279785 | 3.5932201147079468 | 81.86595916748047 | 307.4 |
| 2DLUTH-Strat | O | 8 | 8 | 0 | 0 | 1 | 18.90887975692749 | 3.5676199197769165 | 22.308878898620605 | 188.0 |
| 2DLUTH-Strat | QKV | 8 | 8 | 0 | 0 | 1 | 24.662480354309082 | 3.6080101132392883 | 28.248119354248047 | 222.7 |
| KMeans4D | Down | 32 | 8 | 0 | 0 | 0 | 40.97455978393555 | 4.6740201115608215 | 45.5217981338501 | 276.4 |
| KMeans4D | GateUp | 16 | 4 | 0 | 2 | 0 | 73.21792125701904 | 4.206820130348206 | 77.62435913085938 | 324.2 |
| KMeans4D | O | 16 | 8 | 0 | 0 | 0 | 17.718440294265747 | 3.9496201276779175 | 21.63048028945923 | 193.9 |
| KMeans4D | QKV | 8 | 8 | 0 | 0 | 0 | 23.856120109558105 | 3.579219877719879 | 27.400119304656982 | 229.6 |

| variant | shape | SK1 us/GBs | SK2 | SK4 | SK8 | SK16 | SK32 |
|---|---|---:|---:|---:|---:|---:|---:|
| 2DLUTH-Strat | QKV | 50.0/126 | 38.6/163 | 29.1/217 | 28.2/223 | 29.2/216 | 33.2/189 |
| 2DLUTH-Strat | O | 51.4/82 | 31.8/132 | 23.8/176 | 22.3/188 | 22.9/183 | 25.0/168 |
| 2DLUTH-Strat | GateUp | 88.4/284 | 85.7/294 | 81.9/307 | 84.1/299 | 94.9/265 | 102.9/244 |
| 2DLUTH-Strat | Down | 146.6/86 | 80.2/157 | 55.3/228 | 49.4/255 | 47.3/266 | 49.3/255 |
| KMeans4D | QKV | 47.2/133 | 38.3/164 | 29.0/217 | 27.4/230 | 27.6/228 | 30.2/208 |
| KMeans4D | O | 49.2/85 | 30.3/138 | 23.4/180 | 21.8/192 | 21.6/194 | 22.1/190 |
| KMeans4D | GateUp | 90.0/280 | 84.4/298 | 81.1/310 | 79.4/317 | 77.6/324 | 80.5/313 |
| KMeans4D | Down | 140.9/89 | 77.0/163 | 55.4/227 | 48.9/257 | 46.1/273 | 45.5/276 |
- BF16 measured standalone projections fused: 22.77 ms/tok (true 252-matrix locked ref 24.26 ms/tok).

| variant | gemv ms (cold table sum 36x) | pre ms (108x4096+36x12288 pre4) | total ms/tok | tok/s | graph median us/layer | graph ms/36 | graph tok/s | graph rel maxdiff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2DLUTH-Strat | 6.47 | 0.65 | 7.12 | 140.5 | 193.4 | 6.96 | 143.6 | 0.0 |
| KMeans4D | 6.2 | 0.65 | 6.85 | 146.1 | 186.0 | 6.7 | 149.4 | 0.0 |
- graph KMeans4D runs=[189.2, 186.0, 185.0] min=185.0us/layer; 4 pre-WHT(pre4)+4 GEMV+epi per layer, 2 rotating pools ~96MB; cfgs={'QKV': (8, 8, 0, 0, 0), 'O': (16, 8, 0, 0, 0), 'GateUp': (16, 4, 2, 0, 0), 'Down': (32, 8, 0, 0, 0)}
- graph single-pool hot-cache KMeans4D: 190.1us/layer = 6.84ms/36
- eager rotating 2-pool (raw-stream, no graph) KMeans4D: 187.9us/layer = 6.77ms/36 (147.8 tok/s)
- graph 2DLUTH-Strat runs=[214.0, 193.4, 193.4] min=193.4us/layer; 4 pre-WHT(pre4)+4 GEMV+epi per layer, 2 rotating pools ~96MB; cfgs={'QKV': (8, 8, 0, 0, 1), 'O': (8, 8, 0, 0, 1), 'GateUp': (4, 8, 0, 0, 1), 'Down': (16, 8, 0, 0, 1)}
- graph single-pool hot-cache 2DLUTH-Strat: 197.7us/layer = 7.12ms/36
- eager rotating 2-pool (raw-stream, no graph) 2DLUTH-Strat: 195.6us/layer = 7.04ms/36 (142.0 tok/s)

| config | VGPRs | SGPRs | priv | spillV | occ_est |
|---|---:|---:|---:|---:|---:|
| KMeans4D QKV SK8W8 sf0 mode0 lds0 | 66 | 22 | 0 | 0 | 16 |
| KMeans4D O SK16W8 sf0 mode0 lds0 | 66 | 22 | 0 | 0 | 16 |
| KMeans4D GateUp SK16W4 sf2 mode0 lds0 | 47 | 20 | 0 | 0 | 16 |
| KMeans4D Down SK32W8 sf0 mode0 lds0 | 66 | 22 | 0 | 0 | 16 |
| 2DLUTH-Strat QKV SK8W8 sf0 mode0 lds1 | 66 | 20 | 0 | 0 | 16 |
| 2DLUTH-Strat O SK8W8 sf0 mode0 lds1 | 66 | 20 | 0 | 0 | 16 |
| 2DLUTH-Strat GateUp SK4W8 sf0 mode0 lds1 | 66 | 20 | 0 | 0 | 16 |
| 2DLUTH-Strat Down SK16W8 sf0 mode0 lds1 | 66 | 20 | 0 | 0 | 16 |
| epilogue2 | 14 | 25 | 0 | 0 | 16 |
| wht_pre4 | 14 | 12 | 0 | 0 | 16 |

- SPEED GATE (computed): GateUp/Down>=250GB/s=True, spills==0=True, graph<=7.5ms/tok=True (vs locked BF16 24.26ms -> faster factor 3.62x).

### Step 3 — full 6-module P4aB16 quality & solve time (mean3 dB vs Stock EXL3)

| module | v95 ref mean3 | Strat iter0 -> post | KM4D iter0 -> post |
|---|---:|---:|---:|
| L0.q | -0.19 | -0.31->-0.21 | -0.40->-0.29 |
| L1.q | -0.03 | -0.39->-0.19 | -0.36->-0.23 |
| L1.gate | +1.19 | -2.29->+0.34 | -1.22->+0.44 |
| L1.down | +4.44 | +3.97->+4.19 | +3.91->+4.12 |
| L21.v | -0.39 | -0.60->-0.59 | -0.67->-0.66 |
| L35.down | +0.05 | -0.10->-0.10 | -0.16->-0.15 |
- Strat_P4aB16: n=6 avg mean3 +0.574 dB, wins 2/6, max RMS 32.56%, mean solve 19.5s, mean iter0 6.7s, mean BCD 1.4s, max bit_error 0.0e+00.
- KM4D_P4aB16: n=6 avg mean3 +0.538 dB, wins 2/6, max RMS 32.87%, mean solve 24.6s, mean iter0 11.4s, mean BCD 1.8s, max bit_error 0.0e+00.

| module | run | dWT2 | dC4 | dOOD3 | RMS % | iter0_s | BCD_s | solve_s | bit_error |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L0.q | Strat_P4aB16 | +0.03 | -0.35 | -0.31 | 31.19 | 1.9 | 0.6 | 23.7 | 0.0e+00 |
| L0.q | KM4D_P4aB16 | -0.04 | -0.43 | -0.39 | 31.50 | 3.0 | 0.5 | 8.5 | 0.0e+00 |
| L1.q | Strat_P4aB16 | -0.10 | -0.28 | -0.18 | 32.01 | 1.7 | 0.6 | 5.7 | 0.0e+00 |
| L1.q | KM4D_P4aB16 | -0.15 | -0.32 | -0.22 | 32.28 | 3.0 | 0.5 | 8.5 | 0.0e+00 |
| L1.gate | Strat_P4aB16 | +0.45 | +0.18 | +0.40 | 30.96 | 2.4 | 1.8 | 9.5 | 0.0e+00 |
| L1.gate | KM4D_P4aB16 | +0.55 | +0.27 | +0.49 | 31.26 | 3.4 | 5.2 | 15.1 | 0.0e+00 |
| L1.down | Strat_P4aB16 | +3.97 | +4.32 | +4.27 | 32.56 | 27.1 | 2.5 | 47.7 | 0.0e+00 |
| L1.down | KM4D_P4aB16 | +3.90 | +4.26 | +4.21 | 32.87 | 46.6 | 2.1 | 72.4 | 0.0e+00 |
| L21.v | Strat_P4aB16 | -0.71 | -0.55 | -0.51 | 29.21 | 1.7 | 0.2 | 4.2 | 0.0e+00 |
| L21.v | KM4D_P4aB16 | -0.79 | -0.62 | -0.57 | 29.49 | 3.1 | 0.2 | 7.5 | 0.0e+00 |
| L35.down | Strat_P4aB16 | +0.06 | -0.24 | -0.12 | 31.37 | 5.5 | 2.5 | 26.2 | 0.0e+00 |
| L35.down | KM4D_P4aB16 | +0.01 | -0.30 | -0.16 | 31.62 | 9.3 | 2.1 | 35.4 | 0.0e+00 |
- QUALITY GATE (computed) Strat_P4aB16: avg>=0.75=False, wins>=3=False, RMS<=33.5%=True, solve<=30s=True, bit_error==0=True.
- QUALITY GATE (computed) KM4D_P4aB16: avg>=0.75=False, wins>=3=False, RMS<=33.5%=True, solve<=30s=True, bit_error==0=True.
- v95 reference 6-module avg mean3 = +0.847 dB (from refs109.jsonl, source exp101).
