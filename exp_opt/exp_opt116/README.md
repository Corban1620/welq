# exp116 — Phase 4C Pre-40L Gate: isolated Mia controls, WELQ 4.125-bpw Engram upgrade, SpineINT8 single-pass L0-L3 pilot

ALL Markdown tables below are generated exclusively by `exp_opt116/scripts/make_tables116.py` from `exp_opt116/results/*.jsonl` with hard assertions (exact Markdown cell parity, `bit_error == 0.0` for every quantization/packing record, 0 priv / 0 VGPR spills / 0 SGPR spills on the unchanged audited kernels, exact byte budgets `<= Mia`, zero MANIFEST prompt/row/dataset leakage). No 40-layer quantization was run. Protected `welq_col256_v113.pt`, `welq_sphere_v95.pt`, and all `exp_opt115` artifacts were left untouched (the few exp115 baseline records reused in tables are copied read-only into `exp_opt116/results/refs116.jsonl` with `ref_source`).

## Verdict (honest)

- **Step 0 isolated Mia controls (complete)**: `mia_engram_only` KL **0.017879**, Top-1 **97.330%**, ΔPPL **+0.193%**, cal-row SQNR **23.693 dB / 6.536%**. `mia_l0_3_only` KL **0.026579**, Top-1 **96.911%**, ΔPPL **+0.878%**; `mia_l0_3_plus_engram` KL **0.027423**, Top-1 **96.803%**, ΔPPL **+0.903%**. Mia live B=1 decode: **91.56 tok/s** at ctx128 and **88.87 tok/s** at ctx2048 (heated 128-token decode, peak VRAM ~10.159 GiB).
- **Step 1 WELQ Engram**: `Had128+NF4` (66 B/row = 4.125 bpw = 10560236544 B <= Mia stored 10560240920 B) gets cal SQNR **20.435 dB / 9.512%**, full-encode projection **0.30 min**, and smoke KL **0.017831** vs isolated Mia Engram **0.017879** -> **strictly beats Mia Engram KL** and Top-1 (97.380% vs 97.330%). Target <=0.008 KL was **not met** (honest miss). `Had128+Sym4-4096` has higher SQNR 21.608 dB but worse smoke KL (0.018518); `Had128+V2-L4` does not beat Sym4 by +0.5 dB and projects >10 min, so it was not scored on smoke. `WELQ-Engram*` is locked to **Had128+NF4**, bit_error == 0.0.
- **Step 2 spine + single-pass experts**: Spine bytes **161185664 B <= 161810024 B** using per-row symmetric INT8 on GDN/QSA/shared/router/indexer, WELQ-Col256 4.0 bpw on 13 HyperConnection matrices and 2.0 bpw on the 3 lowest-energy HC down matrices (all-INT8 spine including HC is 179.4 MB > 161.8 MB because Mia GDN/QSA/shared are 5-bpw EXL3, not 8-bpw; exact arithmetic is reported). Plans: Unif20 all 1024 experts 2.0 bpw; Mix1P `{2.0: 1023, 2.5-L9: 0, 3.0-L8: 1}` pre-allocated from sensitivity energy proxy. Exact L0-3 decoder bytes: Unif20 **982220672**, Mix1P **982613888** (both <= Mia decoder 982857320); full bytes including WELQ-Engram*: Unif **11584515224**, Mix **11584908440** (both <= Mia total 11585090432). Mix1P single-pass max layer **166.1 s**, mean **162.4 s** (projected **108.3 min <= 2 h**).
- **Phase 4C gates**: Engram KL strict beat PASS (target <=0.008 MISS, 0.017831); encode <=10 min PASS; bit_error PASS. Isolated L0-L3 byte/time gates: Unif20 decoder/full **982220672/11584515224 B** and Mix1P **982613888/11584908440 B** are both <= Mia (PASS); all bit_error == 0.0 (PASS); Mix1P single-pass max layer **166.07 s <= 180 s**, projected **108.28 min <= 2 h** (PASS). Quality gate FAILS: Mix1P vs `mia_l0_3_only` KL **0.029127** vs **0.026579** = **-9.59% lower** (strict beat FAIL; target 20-30% lower MISS), Top-1 **96.562%** vs **96.911%** (strict beat FAIL); Mix1P+Engram vs `mia_l0_3_plus_engram` KL **0.030448** vs **0.027423** = **-11.03% lower** (strict beat FAIL; target MISS), Top-1 **96.404%** vs **96.803%** (strict beat FAIL); Unif20 BF16-Engram KL 0.029789. No thresholds were moved and Phase 4D / full 40-layer work is not triggered.

## Method notes

- Step 0 extraction (`exp_opt116/scripts/extract_mia116.py`) runs under the existing q4_35b `tabby-venv` ExLlamaV3 runtime: it dequantizes Mia's stored EXL3 tensors for L0-L3 via `LinearEXL3.get_weight_tensor()` into BF16 override safetensors and gathers Mia ngram-trellis rows via `NGramEmbedding.fetch_rows()`, then computes cal-row SQNR. No custom EXL3 dequantizer was written.
- Step 1 codecs live in `welq/quant/engram_codec.py`; all use exact 66 B/row (64 B payload + fp16 row scale), fixed orthonormal Had_128 per row, and were benchmarked on 200,000 deterministic cal rows. `Had128+NF4` uses a 16-level Lloyd-Max Gaussian LUT (32 B); `Had128+Sym4-4096` uses 4096 K-means++ positive 4D centroids + 4 sign bits per 4D group (32 KB LUT); `Had128+V2-L4` is a 16-state x 256-edge Gaussian ICDF trellis. Round-trip payload/scale asserts bit_error == 0.0.
- Step 2 (`exp_opt116/scripts/quant_step2_116.py`) uses the `exp_opt116/scripts/capture_cal116.py` L0-L3 cal256 Hessians (same zero-leakage cal256_qwen4, hit counts verified: all top-8 assignments accounted). Gate/up rare-expert shrink `w=n_prior/(n_tok+n_prior), n_prior=2048`; down exact routed Hessian with isotropic floor `global_mean_diag/max(n_tok,1)`. Spine INT8 is per-row symmetric with fp16 row scale; HC uses WELQ-Col256 4.0 bpw on 13 matrices and 2.0 bpw on the 3 lowest-energy down matrices. Mix1P computes exact per-expert energy proxy `trace(W_g H_eff W_g^T)+trace(W_u H_eff W_u^T)+trace(W_d H_down W_d^T)` once before quantization, then quantizes each expert once at its assigned rate with E_batch=32 experts gate+up (64 strips) / E_batch=8 down. Unif20 reuses the 2.0 group and only additionally quantizes the 1 upgraded experts at 2.0 for the unif variant.
- Limitations: Engram target KL <=0.008 not achieved; best strict-beating codec is Had128+NF4. All-INT8 spine with HC INT8 exceeds Mia's 161.8 MB spine budget (179.4 MB); HC uses 4.0 bpw for 13 matrices and 2.0 bpw for the 3 lowest-energy down matrices, fitting within 161.8 MB (spine slack 624,360 B). After the locked WELQ Engram table (10,560,236,544 B) and exact PLE projections (42,058,008 B), exact full-budget slack is 575,208 B for Unif20 and 181,992 B for Mix1P. No 40-layer quantization or custom inference engine was built.

---

### Step 0 — true apples-to-apples isolated Mia controls on Mia-11 --smoke (15,766 Qwen4 tokens)

| model | Engram cal SQNR dB | L0/L1/L2/L3 SQNR dB | KL nats/tok | Top-1 % | model PPL | ΔPPL % | bytes (stored) | peak VRAM GiB | runtime s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mia_engram_only | 23.693 | n/a | 0.017879 | 97.330 | 2.1541 | 0.193 | 10560240920 | 7.204 | 173.4 |
| mia_l0_3_only | n/a | 23.48/23.27/22.10/20.91 | 0.026579 | 96.911 | 2.1688 | 0.878 | 982857320 | 7.204 | 166.8 |
| mia_l0_3_plus_engram | 23.693 | 23.48/23.27/22.10/20.91 | 0.027423 | 96.803 | 2.1694 | 0.903 | 11585090432 | 7.204 | 170.4 |
| mia_exl3_12gb (full 40L ref) | 23.693 | n/a | 0.091463 | 93.048 | 2.1407 | -0.428 | 21838250284 | 12.649 | 31.2 |

### Step 0 — Mia EXL3-v2-12GB live B=1 decode baseline (q4_35b ExLlamaV3, heated 128-token decode)

| ctx | cache tokens | prompt tokens | generated | tok/s | ms/tok | peak VRAM GiB | load s | decode wall s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 2048 | 128 | 128 | 91.56 | 10.921 | 10.125 | 5.74 | 2.062 |
| 2048 | 2304 | 2048 | 128 | 88.87 | 11.252 | 10.159 | 3.82 | 1.532 |

### Step 1 — WELQ 4.125-bpw Engram bake-off (66 B/row, cal-row SQNR on 200k sample, smoke KL on 15,766 tokens)

| codec | cal SQNR dB | RMS % | KL nats/tok | Top-1 % | ΔPPL % | stored bytes | LUT bytes | encode 200k s | proj full min | CPU decode us/row | bit_error | V2-L4 eligible |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| INT4-naive (exp115) | 18.620 | 11.722 | 0.017806 | 97.355 | 0.618 | 10560236544 | 0 | 0.012 | 0.17 | 1.00 | 0.0 | False |
| Had128+NF4 | 20.435 | 9.512 | 0.017831 | 97.380 | 0.783 | 10560236544 | 32 | 0.023 | 0.30 | 52.89 | 0.0 | True |
| Had128+Sym4-4096 | 21.608 | 8.310 | 0.018518 | 97.279 | 0.068 | 10560236544 | 32768 | 0.377 | 5.02 | 17.06 | 0.0 | True |
| Had128+V2-L4 | 21.533 | 8.382 | n/a (not scored) | n/a (not scored) | n/a (not scored) | 10560236544 | 8192 | 4.135 | 55.14 | 18.78 | 0.0 | False |
| mia_engram_only (reference) | 23.693 | 6.536 | 0.017879 | 97.330 | 0.193 | 10560240920 | n/a | n/a | n/a | n/a | n/a | reference |

### Step 2 — protected SpineINT8 exact byte accounting (INT8 GDN/QSA/shared/router/indexer + HC 4.0/2.0 WELQ + exact norms)

| component | stored bytes |
| --- | --- |
| GDN attn | 100749312 |
| Gated Residual / HyperConnections | 15474688 |
| MoE shared experts | 12607488 |
| QSA attn | 27285504 |
| QSA indexer | 1312000 |
| norms/vectors/conv/block_inject exact BF16 | 1657472 |
| routers | 2099200 |
| SPINE TOTAL | 161185664 |
| Mia exact L0-3 spine budget | 161810024 |
| spine slack | 624360 |

### Step 2 — single-pass quantization timing per layer (spine + experts, bit_error asserted 0.0)

| layer | spine s | Unif20 expert s | Unif20 total s | Unif20 proj40 min | Mix1P expert s | Mix1P total s | Mix1P proj40 min | script wall s | bit_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L0 | 17.67 | 142.2 | 159.8 | 106.6 | 148.4 | 166.1 | 110.7 | 171.8 | 0.0 |
| L1 | 17.19 | 142.2 | 159.4 | 106.3 | 147.9 | 165.1 | 110.0 | 172.4 | 0.0 |
| L2 | 13.20 | 142.1 | 155.3 | 103.5 | 148.9 | 162.2 | 108.1 | 170.5 | 0.0 |
| L3 | 9.40 | 142.0 | 151.4 | 101.0 | 147.0 | 156.4 | 104.2 | 163.2 | 0.0 |
| mean/projected |  |  | 156.5 | 104.3 |  | 162.4 | 108.3 |  |  |

### Step 2 — per-layer output SQNR / RMS% vs BF16 teacher on cal batch (sequential L0-L3 swap)

| pilot | layer | output SQNR dB | output RMS % | max abs diff |
| --- | --- | --- | --- | --- |
| mia_l0_3_only | L0 | 23.477 | 6.701 | 0.1738 |
| mia_l0_3_only | L1 | 23.272 | 6.862 | 0.1738 |
| mia_l0_3_only | L2 | 22.099 | 7.854 | 0.1797 |
| mia_l0_3_only | L3 | 20.914 | 9.001 | 0.1797 |
| mia_l0_3_plus_engram | L0 | 23.477 | 6.701 | 0.1738 |
| mia_l0_3_plus_engram | L1 | 23.274 | 6.860 | 0.1719 |
| mia_l0_3_plus_engram | L2 | 22.101 | 7.851 | 0.1875 |
| mia_l0_3_plus_engram | L3 | 20.911 | 9.005 | 0.1836 |
| welq_unif20 | L0 | 23.403 | 6.759 | 0.1631 |
| welq_unif20 | L1 | 23.213 | 6.908 | 0.1660 |
| welq_unif20 | L2 | 22.093 | 7.858 | 0.1992 |
| welq_unif20 | L3 | 20.970 | 8.943 | 0.1973 |
| welq_mix1p | L0 | 23.403 | 6.759 | 0.1631 |
| welq_mix1p | L1 | 23.213 | 6.908 | 0.1660 |
| welq_mix1p | L2 | 22.093 | 7.858 | 0.1992 |
| welq_mix1p | L3 | 20.970 | 8.943 | 0.1973 |
| welq_unif20_engram_nf4 | L0 | 23.403 | 6.759 | 0.1631 |
| welq_unif20_engram_nf4 | L1 | 23.216 | 6.905 | 0.1660 |
| welq_unif20_engram_nf4 | L2 | 22.086 | 7.865 | 0.1875 |
| welq_unif20_engram_nf4 | L3 | 20.972 | 8.941 | 0.1836 |
| welq_mix1p_engram_nf4 | L0 | 23.403 | 6.759 | 0.1631 |
| welq_mix1p_engram_nf4 | L1 | 23.216 | 6.905 | 0.1660 |
| welq_mix1p_engram_nf4 | L2 | 22.086 | 7.865 | 0.1875 |
| welq_mix1p_engram_nf4 | L3 | 20.972 | 8.941 | 0.1836 |

### Step 2 — true apples-to-apples L0-L3 head-to-head on Mia-11 --smoke (15,766 Qwen4 tokens)

| pilot | L0-3 decoder bytes | full L0-3 bytes incl Engram | L0/L1/L2/L3 SQNR dB | KL nats/tok | Top-1 % | model PPL | ΔPPL % | s/layer | proj 40-layer min | bit_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mia_l0_3_only (BF16 Engram) | 982857320 | n/a (BF16 Engram) | 23.48/23.27/22.10/20.91 | 0.026579 | 96.911 | 2.1688 | 0.878 | n/a | n/a | 0.0 |
| WELQ-L0_3-SpineINT8-Unif20 (BF16 Engram) | 982220672 | n/a (BF16 Engram) | 23.40/23.21/22.09/20.97 | 0.029789 | 96.575 | 2.1510 | 0.051 | 156.5 | 104.3 | 0.0 |
| WELQ-L0_3-SpineINT8-Mix1P (BF16 Engram) | 982613888 | n/a (BF16 Engram) | 23.40/23.21/22.09/20.97 | 0.029127 | 96.562 | 2.1498 | -0.009 | 162.4 | 108.3 | 0.0 |
| mia_l0_3_plus_engram (Mia Engram) | 982857320 | 11585090432 | 23.48/23.27/22.10/20.91 | 0.027423 | 96.803 | 2.1694 | 0.903 | n/a | n/a | 0.0 |
| WELQ-L0_3-SpineINT8-Unif20 + WELQ-Engram* (NF4) | 982220672 | 11584515224 | 23.40/23.22/22.09/20.97 | 0.031180 | 96.454 | 2.1469 | -0.142 | 156.5 | 104.3 | 0.0 |
| WELQ-L0_3-SpineINT8-Mix1P + WELQ-Engram* (NF4) | 982613888 | 11584908440 | 23.40/23.22/22.09/20.97 | 0.030448 | 96.404 | 2.1566 | 0.307 | 162.4 | 108.3 | 0.0 |
