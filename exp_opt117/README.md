# exp117 — Phase 4D: component-swap autopsy, exact BF16 spine, cal512 H_q/H_t, L0 solver sweep and L0-L3 v2 head-to-head

ALL Markdown tables below are generated exclusively by `exp_opt117/scripts/make_tables117.py` from `exp_opt117/results/*.jsonl` with hard assertions: exact Markdown cell parity, `bit_error == 0.0` for every quantization/packing record containing `bit_error_max`, exact byte budgets `<= Mia`, zero leakage vs `welq/eval/MANIFEST.json` (cal512 prompt/row/shingle/substring/dataset disjoint flags and manifest/data SHA on every model run), and `0` priv / `0` VGPR spills / `0` SGPR spills on the unchanged audited kernel set (`audit_ref117.jsonl`, 138 kernels). Isolated Mia and exp116 baseline records reused read-only are in `refs117.jsonl` with `ref_source`. No 40-layer quantization was run; `welq_col256_v113.pt` md5 `92dadb94…`, `welq_sphere_v95.pt` md5 `d61571d4…` verified unchanged in `protected_md5_117.jsonl`, and all `exp_opt115`/`exp_opt116` artifacts were left untouched.

## Verdict (honest)

- **Step 0 swap autopsy (complete)**: baseline exp116 WELQ-Unif20 KL **0.029789** / Top-1 **96.575%**. swap_HC_routers -> BF16 (exact) KL **0.029372** (ΔKL -0.000417); swap_GDN_QSA_shared -> Mia KL **0.030468** (ΔKL +0.000679); swap_routed_gate_up -> Mia KL **0.028010** (ΔKL -0.001779); swap_routed_down -> Mia KL **0.027789** (ΔKL -0.002000); swap_all_routed -> Mia KL **0.026835** (ΔKL -0.002954). Replacing GDN/QSA/shared with Mia worsens KL; BF16 HC/routers and both routed families improve it; all-routed reaches **0.026835** vs isolated Mia **0.026579**. Audit: WELQ expert weight RMS mean 29.03/27.09% vs Mia 31.57/30.31%, while smoke output norm ratio is shrunk 0.9857/0.9686 vs Mia 0.9934/0.9828 -> norm-preserving su_refit is the L0 lever. cal256 coverage: smoke-weighted % hit mass <2048 = **7.379%** (uniform 21.289%). Engram mystery: standalone 0.017879 vs added-on-L0-3 +0.000844 (4.7%); 0 PLE keys in L0-3 overrides, KL non-additive.
- **Step 1 Fix1/Fix2/Fix3**: exact BF16 HC/routers/norms; spine totals: Spine-Col256-4bpw **144,766,848 B** (slack 17,043,176) vs Spine-Hybrid-Match **161,486,720 B** (slack 323,304) <= Mia spine 161,810,024 B; H-weighted spine SQNR Col256 37.193 dB vs Hybrid 36.181 dB. cal512_qwen4: 512×1024 = 524,288 tokens, zero-leakage flags all true; H_seq=0.80 H_q+0.20 H_t capture 189.6 s; smoke-weighted cal512 hits <2048 = **1.206%** (from cal256 7.379%). L0 solver sweep: lowest evaluated L0-only KL **cal512_p0.80_m1.04_n2048 / blend05** (L0 SQNR 23.8103 dB, KL 0.017772, Δ -0.000152 vs mia_l0_only 0.017923); **locked solver = cal512_p1.0_m1.04_n2048 / blend05** (p=1.0/mult=1.04/n_prior=2048, L0 SQNR 23.7380 dB, norm ratio 0.986978, L0-only KL 0.017849, Δ -0.000074 vs Mia, still beating Mia) chosen because p=0.80 spectral balancing added too much per-layer wall time for the <=180 s/layer gate. V2-L15 stays blocked: 2048-state L=11 exceeds the audited 1024-state/1024-thread HIP Viterbi kernel and is rejected by CFGS[2.0] L_options=(10,) (no fabricated L15 numbers).
- **Step 2 v2 head-to-head (complete)**: quantized single-pass L0-L3 with locked solver p=1.0/mult=1.04/n_prior=2048.0/su=blend05; v2-Unif20 decoder/full **982,521,728/11,584,816,280 B**, v2-OptMix (950/62/12 experts 2.0/2.5/3.0) decoder/full **982,710,144/11,585,004,696 B** (both <= Mia budgets PASS). Timing: Unif20 mean/max 169.2/177.3 s/layer (proj40 112.8 min); OptMix mean/max 193.8/199.4 s/layer (proj40 129.2 min) -> time gate FAIL. Smoke KL: Unif20 BF16 **0.026227** (+1.3% vs Mia), OptMix BF16 **0.022775** (+14.3%); Unif20+NF4 **0.026840** (+2.1% vs Mia+Engram), OptMix+NF4 **0.024457** (+10.8%). Quality gates: KL FAIL, Top-1 FAIL (targets <=0.022593/<=0.023310 and >=97.0%): OptMix BF16 is a near miss (KL 0.022775 = 14.3% lower, target 15% missed by 0.000183; Top-1 96.981% vs 97.0% missed by 0.019pp), and OptMix max layer 199.4 s > 180 s (projected 129.2 min > 2 h) because 4-bpw Col256 spine quantization costs 36.8-44.1 s/layer vs Hybrid 0.2-31.1 s/layer; Unif20 single-pass timing PASSES (max 177.3 s, projected 112.8 min). No 40-layer quantization was run; protected checkpoints/exp115-116 artifacts untouched.

---

### Step 0 — component-swap autopsy on Mia-11 --smoke (15,766 Qwen4 tokens; ΔKL vs WELQ baseline)

| model / swap | KL nats/tok | ΔKL vs baseline | Top-1 % | ΔPPL % | L0/L1/L2/L3 SQNR dB |
| --- | --- | --- | --- | --- | --- |
| WELQ-L0_3-exp116-Unif20 baseline (SpineINT8) | 0.029789 | 0.000000 | 96.575 | 0.051 | 23.00/22.63/21.31/20.05 |
| swap_HC_routers -> BF16 (exact) | 0.029372 | -0.000417 | 96.537 | 0.331 | 23.15/22.77/21.46/20.23 |
| swap_GDN_QSA_shared -> Mia | 0.030468 | 0.000679 | 96.467 | 0.465 | 23.05/22.67/21.33/20.07 |
| swap_routed_gate_up -> Mia | 0.028010 | -0.001779 | 96.448 | 0.301 | 23.50/23.17/21.96/20.73 |
| swap_routed_down -> Mia | 0.027789 | -0.002000 | 96.632 | 0.051 | 24.34/23.95/22.53/21.13 |
| swap_all_routed -> Mia | 0.026835 | -0.002954 | 96.784 | 0.169 | 24.93/24.58/23.24/21.85 |
| mia_l0_3_only (isolated Mia reference) | 0.026579 | -0.003210 | 96.911 | 0.878 | 25.32/24.95/23.60/22.22 |

### Step 0 — per-family WELQ-vs-Mia weight RMS and smoke activation output norm ratios

| family | n units | WELQ weight RMS mean % | WELQ weight RMS max % | Mia weight RMS mean % | Mia weight RMS max % | WELQ smoke output norm ratio | Mia smoke output norm ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HC | 16 | 11.740 | 30.221 | 0.000 | 0.000 | 0.999356 | 1.000000 |
| routers | 4 | 2.643 | 3.398 | 0.000 | 0.000 | 0.999946 | 1.000000 |
| GDN | 9 | 1.887 | 2.565 | 3.931 | 4.055 | 0.999950 | 1.000109 |
| QSA | 5 | 1.984 | 2.591 | 3.479 | 4.032 | 0.999973 | 1.000148 |
| shared | 12 | 2.134 | 3.200 | 3.571 | 3.766 | 0.999991 | 1.000054 |
| routed_gate_up | 1024 | 29.031 | 29.651 | 31.567 | 36.059 | 0.985734 | 0.993381 |
| routed_down | 1024 | 27.094 | 29.282 | 30.312 | 38.510 | 0.968584 | 0.982768 |

### Step 0 — cal256 routing hits weighted by smoke routing frequency (999,904 smoke expert assignments)

| scope | min | p10 | p25 | median | max | % smoke-routed mass hits <2048 | uniform % experts <2048 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L0 | 13 | 2837.0 | 4820.0 | 9630.0 | 38114.0 | 4.666 | 16.797 |
| L1 | 11 | 2090.0 | 4205.0 | 10292.0 | 47467.0 | 9.583 | 22.656 |
| L2 | 0 | 2474.0 | 4304.0 | 7567.0 | 61063.0 | 6.849 | 21.094 |
| L3 | 1 | 2264.0 | 4461.0 | 7722.0 | 60777.0 | 8.417 | 24.609 |
| all layers (smoke-weighted) | 0 | 2389.0 | 4532.0 | 8975.0 | 61063.0 | 7.379 | n/a (per-layer above) |

### Step 0 — Engram baseline mystery check (2-line, structural assertions)

| check | KL nats/tok | Engram increment | note |
| --- | --- | --- | --- |
| Engram standalone (mia_engram_only) | 0.017879 | n/a (standalone) | isolated compact ngram table swap; 0 layer overrides; compact table differs from exact BF16 table |
| L0-3 only -> L0-3 + Mia Engram | 0.026579 -> 0.027423 | +0.000844 (4.72% of standalone; naive additive sum 0.044458) | 0 .ple./ngram keys in Mia L0-3 overrides; KL is non-additive (cross-term cancellation) |

### Step 1 Fix1 — exact spine byte accounting: BF16 HC/routers/norms + spine variant comparison

| component | Spine-Col256-4bpw bytes | Spine-Hybrid-Match bytes |
| --- | --- | --- |
| BF16 HyperConnections exact | 67764224 | 67764224 |
| BF16 routers exact | 4194304 | 4194304 |
| BF16 norms/vectors/conv fixed exact | 1002112 | 1002112 |
| Quantized GDN attn | 50466816 | 47321088 |
| Quantized QSA attn | 13674496 | 27285504 |
| Quantized QSA indexer | 1312000 | 1312000 |
| Quantized shared experts | 6352896 | 12607488 |
| SPINE TOTAL | 144766848 | 161486720 |
| Mia exact L0-3 spine budget | 161810024 | 161810024 |
| spine slack vs Mia | 17043176 | 323304 |
| Max quantized spine-main allowed | 88849384 | 88849384 |

### Step 1 Fix1 — Spine-Col256-4bpw vs Spine-Hybrid-Match H-weighted quality on cal512 dense Hessians

| family | Col256-4bpw H-SQNR dB | Hybrid-Match H-SQNR dB | Col256 weight RMS % | Hybrid weight RMS % |
| --- | --- | --- | --- | --- |
| GDN | 37.181 | 35.976 | 7.630 | 9.262 |
| QSA | 38.133 | 45.925 | 7.503 | 1.802 |
| QSA_indexer | 40.685 | 40.685 | 1.707 | 1.707 |
| shared | 32.569 | 37.604 | 7.359 | 2.196 |
| TOTAL (26 spine matrices) | 37.193 | 36.181 | 7.518 | 7.931 |

### Step 1 Fix1 — spine-only smoke layer-output SQNR vs BF16 (BF16 experts; sequential L0-L3 path)

| layer | Col256-4bpw SQNR dB | Hybrid-Match SQNR dB | Col256 RMS % | Hybrid RMS % |
| --- | --- | --- | --- | --- |
| L0 | 33.965 | 32.545 | 2.003 | 2.359 |
| L1 | 33.470 | 32.133 | 2.121 | 2.474 |
| L2 | 31.973 | 30.795 | 2.520 | 2.886 |
| L3 | 30.247 | 29.513 | 3.074 | 3.345 |

### Step 1 Fix2 — cal512_qwen4 zero-leakage provenance and compact Engram cache

| item | value |
| --- | --- |
| n_windows × seq_len | 512 × 1024 = 524288 tokens |
| tokenizer | Qwen4 official chat_template |
| composition | chat: 128, code: 96, math: 48, tool: 48, web_c4: 96, web_fineweb: 48, web_wt2: 48 |
| datasets | allenai/c4; HuggingFaceFW/fineweb-edu; Salesforce/wikitext; tatsu-lab/alpaca; databricks/databricks-dolly-15k; synthetic_public_schema_tools |
| manifest prompt-hash disjoint | True |
| manifest row-hash disjoint | True |
| manifest word-8-shingle disjoint | True |
| normalized substring checked | True |
| cal datasets disjoint from manifest | True |
| Engram compact cache | 3797024 unique rows; table 972038144 B; LUT 640014336 B; 13.9 s |

### Step 1 Fix2 — cal512_qwen4 H_t/H_q capture (H_seq = 0.80 H_q + 0.20 H_t) and weighted coverage

| layer | teacher capture s | quant-blend capture s | teacher % experts <2048 | quant % experts <2048 | H_q vs H_t rel RMS | H_q vs H_t rel max | smoke-weighted % cal512 hits <2048 | weighted median hits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L0 | 18.8 | 24.4 | 8.984 | 9.375 | 0.09068 | 0.68535 | 0.734 | 22656.0 |
| L1 | 23.7 | 29.2 | 7.031 | 7.422 | 0.07143 | 0.37890 | 1.649 | 23463.0 |
| L2 | 23.4 | 21.7 | 10.156 | 10.156 | 0.12448 | 0.91573 | 1.170 | 23811.0 |
| L3 | 24.8 | 23.6 | 10.156 | 10.547 | 0.11964 | 0.72691 | 1.271 | 24655.0 |
| all L0-L3 | 90.7 | 98.9 | 9.082 | 9.375 | 0.12448 | 0.91573 | 1.206 | 23515.0 |

### Step 1 Fix2 — cal512 vs cal256 routing-hit coverage weighted by smoke routing frequency

| scope | min | p10 | p25 | median | max | % hits <2048 (cal512) | % hits <2048 (cal256) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L0 | 46 | 6501.0 | 11385.0 | 22656.0 | 69699.0 | 0.734 | 4.666 |
| L1 | 16 | 5630.0 | 11443.0 | 23463.0 | 130128.0 | 1.649 | 9.583 |
| L2 | 24 | 5861.0 | 10412.0 | 23811.0 | 140989.0 | 1.170 | 6.849 |
| L3 | 2 | 5407.0 | 10362.0 | 24655.0 | 213622.0 | 1.271 | 8.417 |
| all layers (smoke-weighted) | 2 | 5770.0 | 10824.0 | 23515.0 | 213622.0 | 1.206 | 7.379 |

### Step 1 Fix3 — L0-only 256-expert solver micro-sweep (exact packed mode_reencode; L0 SQNR vs BF16; L0-only KL vs mia_l0_only)

| config (p/mult/n_prior) | p_bal | mult | n_prior | su_refit | codec | L0 SQNR dB | L0 output norm ratio | L0-only KL | ΔKL vs mia_l0_only | L0-only Top-1 % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mia_l0_only (isolated Mia L0 reference) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.017923 | 0.000000 | 97.488 |
| p0.80 / mult1.04 / n_prior 512 | 0.80 | 1.04 | 512 | none (su_eff) | L=10 (V2-L14) | 23.2230 | 0.980351 | n/a (SQNR screen) | n/a (SQNR screen) | n/a (SQNR screen) |
| p0.80 / mult1.04 / n_prior 512 | 0.80 | 1.04 | 512 | ridge (exact_ratio) | L=10 (V2-L14) | 23.4909 | 0.983542 | n/a (SQNR screen) | n/a (SQNR screen) | n/a (SQNR screen) |
| p0.80 / mult1.04 / n_prior 512 | 0.80 | 1.04 | 512 | variance-preserving alpha=0.5 blend | L=10 (V2-L14) | 23.8298 | 0.988686 | n/a (SQNR screen) | n/a (SQNR screen) | n/a (SQNR screen) |
| p0.80 / mult1.04 / n_prior 512 | 0.80 | 1.04 | 512 | variance-preserving (var_ratio) | L=10 (V2-L14) | 24.0332 | 0.993964 | 0.018784 | 0.000861 | 97.108 |
| p0.80 / mult1.04 / n_prior 2048 | 0.80 | 1.04 | 2048.0 | none (su_eff) | L=10 (V2-L14) | 23.1879 | 0.979973 | 0.018898 | 0.000974 | 97.235 |
| p0.80 / mult1.04 / n_prior 2048 | 0.80 | 1.04 | 2048.0 | ridge (exact_ratio) | L=10 (V2-L14) | 23.4515 | 0.983078 | 0.018581 | 0.000658 | 97.304 |
| p0.80 / mult1.04 / n_prior 2048 | 0.80 | 1.04 | 2048.0 | variance-preserving alpha=0.5 blend | L=10 (V2-L14) | 23.8103 | 0.988393 | 0.017772 | -0.000152 | 97.323 |
| p0.80 / mult1.04 / n_prior 2048 | 0.80 | 1.04 | 2048.0 | variance-preserving (var_ratio) | L=10 (V2-L14) | 24.0268 | 0.993827 | 0.018178 | 0.000255 | 97.330 |
| p0.80 / mult1.04 / n_prior 8192 | 0.80 | 1.04 | 8192.0 | none (su_eff) | L=10 (V2-L14) | 23.0928 | 0.979243 | n/a (SQNR screen) | n/a (SQNR screen) | n/a (SQNR screen) |
| p0.80 / mult1.04 / n_prior 8192 | 0.80 | 1.04 | 8192.0 | ridge (exact_ratio) | L=10 (V2-L14) | 23.3456 | 0.982130 | n/a (SQNR screen) | n/a (SQNR screen) | n/a (SQNR screen) |
| p0.80 / mult1.04 / n_prior 8192 | 0.80 | 1.04 | 8192.0 | variance-preserving alpha=0.5 blend | L=10 (V2-L14) | 23.7413 | 0.987741 | n/a (SQNR screen) | n/a (SQNR screen) | n/a (SQNR screen) |
| p0.80 / mult1.04 / n_prior 8192 | 0.80 | 1.04 | 8192.0 | variance-preserving (var_ratio) | L=10 (V2-L14) | 23.9844 | 0.993487 | 0.018597 | 0.000673 | 97.361 |
| p1.00 / mult1.08 / n_prior 2048 | 1.00 | 1.08 | 2048.0 | none (su_eff) | L=10 (V2-L14) | 23.2729 | 0.980807 | n/a (SQNR screen) | n/a (SQNR screen) | n/a (SQNR screen) |
| p1.00 / mult1.08 / n_prior 2048 | 1.00 | 1.08 | 2048.0 | ridge (exact_ratio) | L=10 (V2-L14) | 23.4791 | 0.983099 | n/a (SQNR screen) | n/a (SQNR screen) | n/a (SQNR screen) |
| p1.00 / mult1.08 / n_prior 2048 | 1.00 | 1.08 | 2048.0 | variance-preserving alpha=0.5 blend | L=10 (V2-L14) | 23.7640 | 0.987021 | n/a (SQNR screen) | n/a (SQNR screen) | n/a (SQNR screen) |
| p1.00 / mult1.08 / n_prior 2048 | 1.00 | 1.08 | 2048.0 | variance-preserving (var_ratio) | L=10 (V2-L14) | 23.9716 | 0.991005 | 0.018212 | 0.000289 | 97.311 |
| p1.00 / mult1.04 / n_prior 2048 | 1.00 | 1.04 | 2048.0 | none (su_eff) | L=10 (V2-L14) | 23.1139 | 0.979315 | n/a (SQNR screen) | n/a (SQNR screen) | n/a (SQNR screen) |
| p1.00 / mult1.04 / n_prior 2048 | 1.00 | 1.04 | 2048.0 | ridge (exact_ratio) | L=10 (V2-L14) | 23.4522 | 0.983070 | n/a (SQNR screen) | n/a (SQNR screen) | n/a (SQNR screen) |
| p1.00 / mult1.04 / n_prior 2048 | 1.00 | 1.04 | 2048.0 | variance-preserving alpha=0.5 blend | L=10 (V2-L14) | 23.7380 | 0.986978 | 0.017849 | -0.000074 | 97.222 |
| p1.00 / mult1.04 / n_prior 2048 | 1.00 | 1.04 | 2048.0 | variance-preserving (var_ratio) | L=10 (V2-L14) | 23.9477 | 0.990954 | n/a (SQNR screen) | n/a (SQNR screen) | n/a (SQNR screen) |

### Step 1 Fix3 — V2-L15 vs V2-L14 codebook feasibility (honest blocker)

| codebook | states | predecessors/state | edge-table entries | kernel/codec support | L0 SQNR | L0-only KL |
| --- | --- | --- | --- | --- | --- | --- |
| V2-L14 (L=10, k=4) | 1024 | 16 | 16384 | supported (k=4,L=10 HIP kernel + Col256Codec) | measured (all sweep rows above) | measured (L0-only KL above) |
| V2-L15 (L=11, k=4) | 2048 | 16 | 32768 | BLOCKED: HIP kernel s_dp[1024] / launch_bounds(1024) / no LVT(4,11); CFGS[2.0] L_options=(10,) | n/a (blocked, not fabricated) | n/a (blocked, not fabricated) |

### Step 2 — single-pass L0-L3 quantization timing per layer (spine + routed experts; bit_error = 0.0)

| variant | layer | spine s | expert s | quant total s | proj 40-layer min | 2.0 experts | 2.5 experts | 3.0 experts | bit_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v2_unif20 | L0 | 31.1 | 146.2 | 177.3 | 118.2 | 256 | 0 | 0 | 0.0 |
| v2_unif20 | L1 | 30.7 | 146.2 | 176.8 | 117.9 | 256 | 0 | 0 | 0.0 |
| v2_unif20 | L2 | 30.7 | 146.0 | 176.7 | 117.8 | 256 | 0 | 0 | 0.0 |
| v2_unif20 | L3 | 0.2 | 145.8 | 146.0 | 97.3 | 256 | 0 | 0 | 0.0 |
| v2_optmix | L0 | 44.1 | 147.8 | 191.9 | 127.9 | 252 | 4 | 0 | 0.0 |
| v2_optmix | L1 | 43.7 | 148.4 | 192.1 | 128.1 | 249 | 5 | 2 | 0.0 |
| v2_optmix | L2 | 43.7 | 155.7 | 199.4 | 133.0 | 225 | 28 | 3 | 0.0 |
| v2_optmix | L3 | 36.8 | 155.0 | 191.8 | 127.8 | 224 | 25 | 7 | 0.0 |

### Step 2 — exact L0-L3 byte budgets (decoder <= Mia 982,857,320 B; full <= Mia 11,585,090,432 B)

| variant | spine | spine bytes | expert bytes | decoder bytes | Mia decoder ceiling | full bytes | Mia full ceiling | decoder slack B | full slack B | 2.0/2.5/3.0 experts | mean s/layer | max s/layer | proj 40-layer min | bit_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v2_unif20 | hybrid_match | 161486720 | 821035008 | 982521728 | 982857320 | 11584816280 | 11585090432 | 335592 | 274152 | 1024/0/0 | 169.2 | 177.3 | 112.8 | 0.0 |
| v2_optmix | col256_4bpw | 144766848 | 837943296 | 982710144 | 982857320 | 11585004696 | 11585090432 | 147176 | 85736 | 950/62/12 | 193.8 | 199.4 | 129.2 | 0.0 |

### Step 2 — true apples-to-apples L0-L3 v2 head-to-head on Mia-11 --smoke (15,766 Qwen4 tokens)

| pilot | L0-3 decoder bytes | full L0-3 bytes incl Engram | L0/L1/L2/L3 SQNR dB | KL nats/tok | Top-1 % | model PPL | ΔPPL % | s/layer mean | proj 40-layer min | bit_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mia_l0_3_only (BF16 Engram) | 982857320 | n/a (BF16 Engram) | 25.32/24.95/23.60/22.22 | 0.026579 | 96.911 | 2.1688 | 0.878 | n/a | n/a | 0.0 |
| WELQ-L0_3-v2-Unif20 (BF16 Engram) | 982521728 | n/a (BF16 Engram) | 23.75/23.45/22.25/21.05 | 0.026227 | 96.822 | 2.1487 | -0.060 | 169.2 | 112.8 | 0.0 |
| WELQ-L0_3-v2-OptMix (BF16 Engram) | 982710144 | n/a (BF16 Engram) | 23.98/23.69/22.62/21.53 | 0.022775 | 96.981 | 2.1607 | 0.498 | 193.8 | 129.2 | 0.0 |
| mia_l0_3_plus_engram (Mia Engram) | 982857320 | 11585090432 | 25.32/24.95/23.59/22.21 | 0.027423 | 96.803 | 2.1694 | 0.903 | n/a | n/a | 0.0 |
| WELQ-L0_3-v2-Unif20 + WELQ-Engram* (NF4) | 982521728 | 11584816280 | 23.75/23.44/22.24/21.05 | 0.026840 | 96.714 | 2.1496 | -0.015 | 169.2 | 112.8 | 0.0 |
| WELQ-L0_3-v2-OptMix + WELQ-Engram* (NF4) | 982710144 | 11585004696 | 23.98/23.69/22.62/21.52 | 0.024457 | 96.848 | 2.1613 | 0.528 | 193.8 | 129.2 | 0.0 |

### Step 2 — final Phase 4D gate evaluation (honest PASS/FAIL from recorded results)

| gate | threshold | measured | status |
| --- | --- | --- | --- |
| KL >=15% lower than isolated Mia | <=0.022593 BF16 / <=0.023310 NF4 | Unif20 BF16: 0.026227 (1.3% lower); OptMix BF16: 0.022775 (14.3% lower); Unif20 +NF4: 0.026840 (2.1% lower); OptMix +NF4: 0.024457 (10.8% lower) | FAIL |
| Top-1 agreement >= 97.0% | >= 97.0% all four rows | Unif20 BF16: 96.822%; OptMix BF16: 96.981%; Unif20 +NF4: 96.714%; OptMix +NF4: 96.848% | FAIL |
| Single-pass quant time <= 180 s/layer and proj40 <= 2 h | <=180 s/layer; <=120 min | Unif20 BF16: 177.3 s/layer max, 112.8 min proj40; OptMix BF16: 199.4 s/layer max, 129.2 min proj40; Unif20 +NF4: 177.3 s/layer max, 112.8 min proj40; OptMix +NF4: 199.4 s/layer max, 129.2 min proj40 | FAIL |
| Decoder bytes <= Mia | <= 982,857,320 B | v2_unif20: 982521728; v2_optmix: 982710144 | PASS |
| Full bytes incl WELQ-Engram* <= Mia | <= 11,585,090,432 B | v2_unif20: 11584816280; v2_optmix: 11585004696 | PASS |
| bit_error == 0.0 all quant records | == 0.0 | all exp117 jsonl with bit_error_max: 0.0 | PASS |
| Zero leakage vs MANIFEST | all flags true + manifest/data sha match | cal512 and all eval runs: True | PASS |
| Kernel audit 0 priv / 0 spills | 0/0/0 across 138 kernels | audit_ref117: 0 priv, 0 spillS, 0 spillV | PASS |

---

## Reproduction

- Scripts: `exp_opt117/scripts/` (`step0_audit117.py`, `eval_smoke117.py` + `qwen4_stream117.py`, `build_cal512_117.py`, `capture_cal512_117.py`, `l0_solver_sweep117.py`, `plan117.py`, `quant_spine117.py`, `fix1_spine117.py`, `quant_final117.py`, `smoke_layer_sqnr117.py`, `l15_blocker117.py`, `extract_spine_only117.py`, `engram_mystery117.py`, `fix2_meta117.py`, `protected_md5_117.py`, `make_tables117.py`).
- All results JSONL live in `exp_opt117/results/`; large calibration Hessians and override tensors live under ignored `exp_opt117/work/`.
- `make_tables117.py` rewrites this README deterministically and fails closed on any assertion or cell-parity mismatch.
