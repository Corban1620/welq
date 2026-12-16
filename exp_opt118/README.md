# exp118 — Phase 4E: full 40-layer sequential WELQ-Col256-OptMix Qwen4-35B-A3B build and full Mia-11 head-to-head

ALL Markdown tables below are generated exclusively by `exp_opt118/scripts/make_tables118.py` from `exp_opt118/results/*.jsonl` with hard assertions and strict cell-parity round-trip checks: `bit_error == 0.0` on all 40 layers and every quantisation subrecord, exact byte budgets `<= Mia` (GPU text excl./incl. `lm_head`, `lm_head`, Engram), zero leakage vs `welq/eval/MANIFEST.json` for the reused zero-leakage `cal512_qwen4` (512 windows, 524,288 tokens), `0` priv / `0` VGPR spills / `0` SGPR spills across the compiled gemv HIP audit, and exact token-count parity (160 conversations, 116,007 Qwen4-tokenizer assistant tokens, 11 domains). Protected checkpoints `welq_col256_v113.pt` and `welq_sphere_v95.pt` were verified unchanged; `exp_opt115`/`exp_opt116`/`exp_opt117` artifacts were used read-only (the two smoke baseline records reused for comparison are copied into `results/refs118.jsonl` with `ref_source`).

**Overall verdict: HONEST GATE FAIL / SEE TABLE.** WELQ v118 full Mia-11 Overall KL **0.086271** vs Mia **0.088267** (2.26% lower; 10% gate FAIL, 15% target FAIL), Overall Top-1 **93.180%** vs **93.016%** (+0.164 pp; PASS), domain KL wins **9/11** (PASS). Exact bytes: GPU text excl. lm_head **10,894,110,720 B** (10.1459 GiB <= 10.1478 GiB), incl. lm_head **11,276,026,880 B** (10.5016 GiB <= 10.5035 GiB), Engram **10,560,236,544 B** (<= 10,560,240,920 B). Honest lm_head miss: locked INT6 `lm_head` **381,916,160 B** has ΔKL **0.000790** PASS and Top-1 **99.2135%** (99.5% gate MISS; per-group-128 INT6 exceeds the byte ceiling).

## Summary of work

- **Step 0** — exact per-layer L0..L39 Mia byte map and global ceilings recorded (40 layers). L0 spine `P2B16 [0.35,0.06]` vs `P4aB16`: GDN H-SQNR **38.1232** -> **38.0834 dB** (|Δ| = **0.0398 dB <= 0.05** PASS); wall **43.54 -> 29.77 s** (observed **1.463x** speedup, not the originally hoped ~20 s; reported honestly). `P2B16` locked. `lm_head` locked to `had2048_unif_int6` with per-row fp16 scale, scale_factor=1.15, LS refine=2: **381,916,160 B <= 381,920,260 B**, ΔKL **0.000790 <= 0.0015** PASS, Top-1 **99.2135%** (honest miss vs 99.5%; all tested INT6 variants miss, per-group-128 INT6 is over budget).
- **Step 1** — full Engram Had128+NF4 encode: **10,560,236,544 B** = 66 B/row x 160,003,584 rows <= 10,560,240,920 B; random 100,000-row reload `bit_error == 0.0`; sample SQNR **20.4363 dB / RMS 9.5101%**; total wall 50.5 s (GPU encode 5.6 s).
- **Step 1 40-layer build** — sequential `H_seq = 0.80 H_q + 0.20 H_t` capture with exact BF16 HC/routers/norms + Spine-Col256-4bpw + single-pass sensitivity x routing-frequency expert allocation inside strict cumulative Mia budgets; every layer saved atomically and reloaded for packed forward. 40/40 `bit_error == 0.0`, 40/40 repack equality and expert coverage; total wall **158.5 min** (mean **237.8 s/layer**, max **290.1 s**; max capture 23.4 s, spine 39.8 s, experts 160.6 s); cal512 hidden SQNR mean **14.2514 dB**, mean/max weight RMS **26.8966/29.8000%**; expert bit-mix totals across 40 layers **2.0 9289 / 2.5 832 / 3.0 119** (of 10,240 assignments); layer stored total **9,868,587,008 B <= 9,870,565,392 B** (carry 1,978,384 B); 40-layer wall-clock breakdown table below.
- **Step 1 kernels** — native `welq/kernels/gemv_col256.hip` dense (spine 4.0 bpw) and fused Top-8 MoE (all assigned expert rates) parity on reloaded **L0,L2,L3,L39**: **26 dense + 12 MoE** checks all PASS (cos >= 0.999999, rel_L2 <= 1e-5); compile resource audit `226` functions across `WELQ_LOGN=7` and `WELQ_LOGN=10`: **0 priv / 0 VGPR spills / 0 SGPR spills**.
- **Step 2 smoke** — 24 conversations / 15,766 Qwen4 assistant tokens; WELQ v118 smoke KL **0.084489**, Top-1 **93.410%**, ΔPPL **-1.264%**, peak VRAM **7.210 GiB**, wall **176.2 s**; cached-hidden `v118 + BF16 lm_head` vs `INT6 lm_head` check total wall **9.05 s <= 30 s** PASS, ΔKL **0.000607 <= 0.0015** PASS. Full comparable Mia smoke reference KL **0.091463** / Top-1 **93.048%**.
- **Step 2 full** — BF16 teacher cache + Mia EXL3-v2-12GB (`q4_35b` ExLlamaV3) + WELQ v118 packed streaming on all 160 conversations / 116,007 assistant tokens / 11 domains. BF16 PPL **2.1493**; Mia KL **0.088267**, Top-1 **93.016%**, ΔPPL **-1.058%**; WELQ KL **0.086271**, Top-1 **93.180%**, ΔPPL **-0.424%**. Wall times: teacher 651.1 s, Mia 211.5 s, WELQ 447.7 s (peak VRAM WELQ 7.671 GiB; Mia 10.640 GiB; Mia full eval applies the ExLlamaV3 lm_head to target hidden rows in 256-row chunks to fit 16 GB and its smoke cross-check reproduces exp115 Mia smoke within 1.4e-5 KL).
- **Honest limitations** — (1) locked INT6 `lm_head` Top-1 misses the 99.5% Step-0 gate; (2) the 40-layer build wall is 158.5 min (above the internal 120 min target, not a release gate); (3) kernel parity was verified on L0,L2,L3,L39, while full-model evaluation stream-decodes packed layers in PyTorch (no end-to-end custom engine decode t/s measurement was part of exp118); (4) WELQ-Engram full evaluation uses NF4 rows decoded from the packed v118 file; (5) quality gate outcome is reported literally in the final gate table above without moving thresholds.

### Step 0 — global Mia EXL3-v2-12GB byte ceilings

| component | ceiling source | bytes | GiB | status |
| --- | --- | --- | --- | --- |
| GPU text excl. lm_head | Mia EXL3-v2-12GB metadata sum | 10,896,089,104 | 10.1478 | release gate |
| lm_head | Mia EXL3-v2-12GB metadata | 381,920,260 | 0.3557 | release gate |
| GPU text incl. lm_head | Mia EXL3-v2-12GB metadata | 11,278,009,364 | 10.5035 | release gate |
| Engram / ngram_embedding | Mia EXL3-v2-12GB metadata | 10,560,240,920 | 9.8350 | release gate |
| non-layer fixed (embed + mixer) | exact BF16 embed 1,017,118,720 + mixer 8,404,992 | 1,025,523,712 | 0.9551 | fixed |
| sum of 40 layer budgets | L0..L39 Mia metadata | 9,870,565,392 | 9.1927 | exact |

### Step 0 — exact per-layer Mia byte map (L0..L39; excludes separate Engram file)

| layer | type | GDN | QSA | QSA_indexer | PLE projections | HC | routed_experts | shared_experts | routers | Mia layer bytes | follows_ngram |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 1 | GDN | 21,278,988 | 0 | 0 | 41,992,192 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 288,508,184 | True |
| 2 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 3 | QSA | 0 | 17,083,408 | 988,932 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 243,309,344 | False |
| 4 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 5 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 6 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 7 | QSA | 0 | 17,083,408 | 988,932 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 243,309,344 | False |
| 8 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 9 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 10 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 11 | QSA | 0 | 17,083,408 | 988,932 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 243,309,344 | False |
| 12 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 13 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 14 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 15 | QSA | 0 | 17,083,408 | 988,932 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 243,309,344 | False |
| 16 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 17 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 18 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 19 | QSA | 0 | 17,083,408 | 988,932 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 243,309,344 | False |
| 20 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 21 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 22 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 23 | QSA | 0 | 17,083,408 | 988,932 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 243,309,344 | False |
| 24 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 25 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 26 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 27 | QSA | 0 | 17,083,408 | 988,932 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 243,309,344 | False |
| 28 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 29 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 30 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 31 | QSA | 0 | 17,083,408 | 988,932 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 243,309,344 | False |
| 32 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 33 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 34 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 35 | QSA | 0 | 17,083,408 | 988,932 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 243,309,344 | False |
| 36 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 37 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 38 | GDN | 21,278,988 | 0 | 0 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 246,515,992 | False |
| 39 | QSA | 0 | 17,083,408 | 988,932 | 0 | 16,941,056 | 205,261,824 | 1,985,548 | 1,048,576 | 243,309,344 | False |

### Step 0 — L0 spine P4aB16 [0.45,0.20,0.08,0.03] vs P2B16 [0.35,0.06] (|ΔSQNR| <= 0.05 dB gate)

| matrix | P4aB16 SQNR dB | P2B16 SQNR dB | ΔSQNR dB | P4a wall s | P2 wall s | stored bytes |
| --- | --- | --- | --- | --- | --- | --- |
| linear_attn.in_proj_qkv.weight | 37.1712 | 37.1318 | 0.0394 | 19.71 | 13.39 | 8,409,088 |
| linear_attn.in_proj_z.weight | 39.8344 | 39.7927 | 0.0417 | 9.81 | 6.73 | 4,206,592 |
| linear_attn.out_proj.weight | 34.7322 | 34.7322 | 0.0000 | 9.73 | 6.69 | 4,206,592 |
| mlp.shared_expert.down_proj.weight | 41.6852 | 41.6852 | 0.0000 | 1.34 | 0.96 | 529,408 |
| mlp.shared_expert.gate_proj.weight | 40.0143 | 40.0143 | 0.0000 | 1.48 | 1.00 | 529,408 |
| mlp.shared_expert.up_proj.weight | 41.3199 | 41.3199 | 0.0000 | 1.48 | 1.01 | 529,408 |
| TOTAL GDN H-SQNR (dB) | 38.1232 | 38.0834 | 0.0398 | 43.54 | 29.77 | 18,410,496 |

### Step 0 — lm_head candidate / trial screen on cached smoke hidden states

| candidate | transform/codec | bytes | KL nats/token | Top-1 % | note |
| --- | --- | --- | --- | --- | --- |
| bf16_base (none) | BF16 reference | 1,017,118,720 | 0.000001 | 100.0000 | ineligible (> Mia lm_head) |
| had2048_unif_int6 (had2048) | BF16 reference | 381,916,160 | 0.000790 | 99.2135 | eligible by bytes |
| had128_unif_ref2 | had128/unif ref2 | n/a | 0.000885 | 99.1247 | wall 13.4 s |
| had128_gauss64 | had128/gauss ref2 | n/a | 0.001859 | 98.7632 | wall 12.6 s |
| had2048_unif_ref2 | had2048/unif ref2 | n/a | 0.000838 | 99.2516 | wall 12.4 s |
| had2048_gauss64 | had2048/gauss ref2 | n/a | 0.001641 | 98.8266 | wall 12.5 s |
| had128sign_gauss64 | had128_sign/gauss ref2 | n/a | 0.001709 | 98.7949 | wall 12.5 s |
| had2048_sign42_f1.0 | uniform/int6 | n/a | 0.000869 | 99.1754 | wall 13.7 s |
| had2048_nosign_f1.05 | uniform/int6 | n/a | 0.000838 | 99.0866 | wall 12.7 s |
| had2048_nosign_f1.10 | uniform/int6 | n/a | 0.000821 | 99.2579 | wall 12.7 s |
| had2048_sign7_f1.05 | uniform/int6 | n/a | 0.000838 | 99.1691 | wall 12.6 s |
| had2048_f1.15 | uniform/int6 | n/a | 0.000788 | 99.2642 | wall 13.5 s |
| had2048_f1.20 | uniform/int6 | n/a | 0.000926 | 99.2960 | wall 12.5 s |
| had2048_f1.30 | uniform/int6 | n/a | 0.001217 | 99.1057 | wall 12.5 s |

### Step 0 — lm_head locked encoding and gates

| field | value | gate | status |
| --- | --- | --- | --- |
| chosen | had2048_unif_int6 | exact | locked |
| bytes | 381,916,160 <= 381,920,260 | <= Mia lm_head | PASS |
| abs(ΔKL) vs BF16 | 0.000790 | <= 0.0015 | PASS |
| Top-1 agreement | 99.2135% | >= 99.5% | FAIL (honest miss) |
| per-group-128 INT6 bytes | 389,365,760 | <= 381,920,260 | ineligible |
| locked frozen file | exp_opt118/work_repo/lm_head_int6.bin | sha/bytes verified | frozen |

### Step 1 — full Engram Had128+NF4 encode (160,003,584 rows, 66 B/row)

| codec | bytes/row | stored bytes | Mia ceiling bytes | slack bytes | LUT bytes | reload rows | reload bit_error | sample SQNR dB | sample RMS % | encode GPU s | total wall s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Had128+NF4 | 66 | 10,560,236,544 | 10,560,240,920 | 4,376 | 32 | 100,000 | 0.0 | 20.4363 | 9.5101 | 5.6 | 50.5 |

### Step 1 — full 40-layer sequential WELQ-Col256-OptMix build (cal512_qwen4, H_seq=0.80 H_q+0.20 H_t)

| layer | type | spine B | experts B | stored B | Mia budget B | carry B | n 2.0 | n 2.5 | n 3.0 | mean RMS % | max RMS % | cal SQNR dB | cal RMS % | bit_error | wall s | capture teacher s | spine s | expert s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 66,432 | 229 | 26 | 1 | 26.9114 | 29.4000 | 25.3466 | 5.4034 | 0.0 | 255.9 | 14.7 | 38.6 | 160.6 |
| 1 | GDN | 78,790,320 | 209,717,248 | 288,507,568 | 288,508,184 | 67,048 | 232 | 20 | 4 | 27.0624 | 29.7300 | 24.8653 | 5.7113 | 0.0 | 290.1 | 23.4 | 39.8 | 156.8 |
| 2 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 133,480 | 231 | 22 | 3 | 27.0332 | 29.8000 | 23.6582 | 6.5628 | 0.0 | 239.6 | 12.1 | 38.5 | 154.0 |
| 3 | QSA | 34,570,012 | 208,734,208 | 243,304,220 | 243,309,344 | 138,604 | 236 | 17 | 3 | 27.0429 | 29.7200 | 22.4931 | 7.5049 | 0.0 | 233.3 | 11.8 | 32.5 | 152.4 |
| 4 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 205,036 | 231 | 22 | 3 | 26.9700 | 29.4200 | 21.5739 | 8.3427 | 0.0 | 238.2 | 12.2 | 38.3 | 156.0 |
| 5 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 271,468 | 233 | 18 | 5 | 26.9984 | 29.5600 | 21.0297 | 8.8821 | 0.0 | 232.1 | 12.0 | 38.1 | 151.4 |
| 6 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 337,900 | 232 | 20 | 4 | 26.9817 | 29.4300 | 20.7960 | 9.1244 | 0.0 | 239.4 | 12.2 | 38.5 | 151.0 |
| 7 | QSA | 34,570,012 | 208,734,208 | 243,304,220 | 243,309,344 | 343,024 | 235 | 19 | 2 | 26.9764 | 29.3200 | 20.5157 | 9.4236 | 0.0 | 230.7 | 12.7 | 31.9 | 151.4 |
| 8 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 409,456 | 231 | 22 | 3 | 26.9484 | 29.4400 | 20.0583 | 9.9331 | 0.0 | 238.5 | 12.8 | 38.1 | 151.9 |
| 9 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 475,888 | 231 | 22 | 3 | 26.9609 | 29.4300 | 19.2727 | 10.8734 | 0.0 | 242.4 | 12.4 | 38.1 | 154.9 |
| 10 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 542,320 | 230 | 24 | 2 | 26.9254 | 29.3700 | 18.8867 | 11.3675 | 0.0 | 249.3 | 12.5 | 38.7 | 158.8 |
| 11 | QSA | 34,570,012 | 208,734,208 | 243,304,220 | 243,309,344 | 547,444 | 235 | 19 | 2 | 26.9565 | 29.3700 | 17.6332 | 13.1322 | 0.0 | 237.8 | 12.1 | 32.3 | 156.0 |
| 12 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 613,876 | 233 | 18 | 5 | 26.9416 | 29.4000 | 16.1908 | 15.5045 | 0.0 | 243.3 | 12.5 | 38.2 | 154.5 |
| 13 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 680,308 | 233 | 18 | 5 | 26.9124 | 29.3600 | 14.5920 | 18.6381 | 0.0 | 242.1 | 13.2 | 38.0 | 150.8 |
| 14 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 746,740 | 231 | 22 | 3 | 27.0292 | 29.3600 | 16.4009 | 15.1340 | 0.0 | 231.8 | 12.3 | 38.1 | 151.7 |
| 15 | QSA | 34,570,012 | 208,734,208 | 243,304,220 | 243,309,344 | 751,864 | 234 | 21 | 1 | 26.9495 | 29.3300 | 15.9065 | 16.0204 | 0.0 | 230.1 | 16.2 | 32.0 | 152.7 |
| 16 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 818,296 | 232 | 20 | 4 | 26.8326 | 29.1900 | 14.8705 | 18.0499 | 0.0 | 232.0 | 13.8 | 38.2 | 151.2 |
| 17 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 884,728 | 234 | 16 | 6 | 26.9045 | 29.3000 | 12.5746 | 23.5109 | 0.0 | 234.8 | 12.1 | 38.1 | 149.8 |
| 18 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 951,160 | 234 | 16 | 6 | 26.9373 | 29.2700 | 12.5436 | 23.5951 | 0.0 | 241.4 | 17.8 | 38.1 | 149.9 |
| 19 | QSA | 34,570,012 | 208,734,208 | 243,304,220 | 243,309,344 | 956,284 | 236 | 17 | 3 | 26.9971 | 29.2200 | 12.1340 | 24.7343 | 0.0 | 226.2 | 12.1 | 31.9 | 149.9 |
| 20 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 1,022,716 | 230 | 24 | 2 | 26.9225 | 29.2400 | 11.6059 | 26.2849 | 0.0 | 239.1 | 12.0 | 38.1 | 153.9 |
| 21 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 1,089,148 | 232 | 20 | 4 | 26.9140 | 29.2600 | 10.3734 | 30.2922 | 0.0 | 239.1 | 12.2 | 38.4 | 152.8 |
| 22 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 1,155,580 | 232 | 20 | 4 | 26.9862 | 29.3300 | 9.4007 | 33.8819 | 0.0 | 234.5 | 11.9 | 38.1 | 150.8 |
| 23 | QSA | 34,570,012 | 208,734,208 | 243,304,220 | 243,309,344 | 1,160,704 | 235 | 19 | 2 | 26.9686 | 29.2300 | 8.5060 | 37.5578 | 0.0 | 232.1 | 16.5 | 31.9 | 151.0 |
| 24 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 1,227,136 | 230 | 24 | 2 | 27.0488 | 29.5100 | 8.5167 | 37.5116 | 0.0 | 240.4 | 13.1 | 38.1 | 154.7 |
| 25 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 1,293,568 | 229 | 26 | 1 | 26.9200 | 29.2900 | 9.4924 | 33.5259 | 0.0 | 240.9 | 12.2 | 38.1 | 153.7 |
| 26 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 1,360,000 | 230 | 24 | 2 | 26.9620 | 29.3000 | 9.2439 | 34.4987 | 0.0 | 238.7 | 12.0 | 38.1 | 152.7 |
| 27 | QSA | 34,570,012 | 208,734,208 | 243,304,220 | 243,309,344 | 1,365,124 | 234 | 21 | 1 | 26.9326 | 29.1900 | 9.1998 | 34.6745 | 0.0 | 230.0 | 11.8 | 31.9 | 155.6 |
| 28 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 1,431,556 | 230 | 24 | 2 | 26.8353 | 29.2400 | 9.2994 | 34.2790 | 0.0 | 238.2 | 12.2 | 38.1 | 152.8 |
| 29 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 1,497,988 | 229 | 26 | 1 | 26.7640 | 29.1200 | 9.9931 | 31.6479 | 0.0 | 234.4 | 13.3 | 38.1 | 153.1 |
| 30 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 1,564,420 | 231 | 22 | 3 | 26.7954 | 29.1400 | 9.9568 | 31.7805 | 0.0 | 231.7 | 11.9 | 38.1 | 151.4 |
| 31 | QSA | 34,570,012 | 208,734,208 | 243,304,220 | 243,309,344 | 1,569,544 | 234 | 21 | 1 | 26.8674 | 29.2300 | 9.7636 | 32.4951 | 0.0 | 229.1 | 11.7 | 31.9 | 154.8 |
| 32 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 1,635,976 | 230 | 24 | 2 | 26.7333 | 29.1400 | 9.6488 | 32.9278 | 0.0 | 235.6 | 12.2 | 38.1 | 152.2 |
| 33 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 1,702,408 | 232 | 20 | 4 | 26.7216 | 28.9700 | 11.1922 | 27.5669 | 0.0 | 235.3 | 12.3 | 38.1 | 155.4 |
| 34 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 1,768,840 | 229 | 26 | 1 | 26.7354 | 28.9900 | 11.0386 | 28.0589 | 0.0 | 231.8 | 11.9 | 38.0 | 152.9 |
| 35 | QSA | 34,570,012 | 208,734,208 | 243,304,220 | 243,309,344 | 1,773,964 | 235 | 19 | 2 | 26.7846 | 29.0700 | 10.9287 | 28.4163 | 0.0 | 229.4 | 11.7 | 31.9 | 150.2 |
| 36 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 1,840,396 | 230 | 24 | 2 | 26.5777 | 28.7900 | 10.3280 | 30.4510 | 0.0 | 238.0 | 12.2 | 38.1 | 152.8 |
| 37 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 1,906,828 | 232 | 20 | 4 | 26.6580 | 29.0500 | 10.3634 | 30.3269 | 0.0 | 229.8 | 12.2 | 38.1 | 150.7 |
| 38 | GDN | 36,732,312 | 209,717,248 | 246,449,560 | 246,515,992 | 1,973,260 | 237 | 10 | 9 | 26.7217 | 29.0300 | 10.2236 | 30.8191 | 0.0 | 242.4 | 12.0 | 38.1 | 154.4 |
| 39 | QSA | 34,570,012 | 208,734,208 | 243,304,220 | 243,309,344 | 1,978,384 | 235 | 19 | 2 | 26.7425 | 29.0500 | 9.6394 | 32.9633 | 0.0 | 232.2 | 12.7 | 31.8 | 151.5 |

### Step 1 — 40-layer wall-clock breakdown and expert bit-mix totals

| stage / metric | total | mean per layer | max per layer |
| --- | --- | --- | --- |
| expert bit-mix 2.0 / 2.5 / 3.0 (of 10,240 assignments) | 9289 / 832 / 119 | - | - |
| capture teacher BF16 + H_t/counts (s) | 519.1 | 12.98 | 23.42 |
| capture quantized-prefix BF16 + H_q, H_seq blend (s) | 628.9 | 15.72 | 36.89 |
| spine quantization (s) | 1467.3 | 36.68 | 39.78 |
| routed-expert allocation + quantization (s) | 6123.1 | 153.08 | 160.55 |
| save + reload packed forward + SQNR + misc (s) | 773.2 | 19.33 | - |
| total measured build wall (s) | 9511.6 | 237.79 | 290.15 |

### Step 1 — quantisation subrecords by family/rate (all 40 layers; every bit_error_max == 0.0)

| kind | bpw | records | min rms | max rms | max bit_error |
| --- | --- | --- | --- | --- | --- |
| expert118 | 2.0 | 640 | 0.2673 | 0.2980 | 0.0000 |
| expert118 | 2.5 | 80 | 0.1957 | 0.2107 | 0.0000 |
| expert118 | 3.0 | 80 | 0.1400 | 0.1511 | 0.0000 |
| spine118 | 4.0 | 250 | 0.0713 | 0.0774 | 0.0000 |
| spine118 | 8.0 | 10 | 0.0146 | 0.0228 | 0.0000 |
| expert118 batch totals | 2.0/2.5/3.0 | 800 | 0.1400 | 0.2980 | 0.0000 |

### Step 1 — checkpoint integrity and exact release byte gates

| check / byte gate | measured | ceiling | status |
| --- | --- | --- | --- |
| layers complete | 40/40 | 40/40 | PASS |
| bit_error_all_zero (build+subrecords+integrity) | True | true | PASS |
| repack_equal_all | True | true | PASS |
| repack checks / tensors checked | 490 / 1129 | > 0 | PASS |
| lm_head pack mismatches | 0 | 0 | PASS |
| GPU text excl. lm_head | 10,894,110,720 B (10.1459 GiB) | <= 10,896,089,104 | PASS |
| GPU text incl. lm_head | 11,276,026,880 B (10.5016 GiB) | <= 11,278,009,364 | PASS |
| lm_head file | 381,916,160 B | <= 381,920,260 | PASS |
| Engram file + LUT | 10,560,236,576 B | <= 10,560,240,920 | PASS |
| Engram reload bit_error | 0.0 | 0.0 | PASS |
| calibration leakage | True | zero leakage | PASS |

### Step 1 — native gemv_col256.hip dense and fused Top-8 MoE parity on reloaded L0,L2,L3,L39

| kernel | layer | test | shape | codec | config | cos | rel_L2 | maxdiff | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dense | - | linear_attn.in_proj_qkv.weight | 8192x2048 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 0.999999821 | 4.643e-07 | 2.146e-06 | PASS |
| dense | - | linear_attn.in_proj_z.weight | 4096x2048 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 1.000000000 | 4.689e-07 | 2.265e-06 | PASS |
| dense | - | linear_attn.out_proj.weight | 2048x4096 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 1.000000119 | 6.024e-07 | 3.785e-06 | PASS |
| dense | - | mlp.shared_expert.down_proj.weight | 2048x512 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 1.000000119 | 2.581e-07 | 4.768e-07 | PASS |
| dense | - | mlp.shared_expert.gate_proj.weight | 512x2048 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 1.000000000 | 4.706e-07 | 1.132e-06 | PASS |
| dense | - | mlp.shared_expert.up_proj.weight | 512x2048 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 1.000000000 | 4.693e-07 | 1.132e-06 | PASS |
| dense | - | linear_attn.in_proj_qkv.weight | 8192x2048 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 1.000000000 | 4.567e-07 | 2.146e-06 | PASS |
| dense | - | linear_attn.in_proj_z.weight | 4096x2048 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 1.000000119 | 4.504e-07 | 1.967e-06 | PASS |
| dense | - | linear_attn.out_proj.weight | 2048x4096 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 0.999999940 | 6.183e-07 | 3.934e-06 | PASS |
| dense | - | mlp.shared_expert.down_proj.weight | 2048x512 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 0.999999881 | 2.987e-07 | 9.537e-07 | PASS |
| dense | - | mlp.shared_expert.gate_proj.weight | 512x2048 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 1.000000000 | 4.427e-07 | 1.781e-06 | PASS |
| dense | - | mlp.shared_expert.up_proj.weight | 512x2048 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 1.000000000 | 4.378e-07 | 1.431e-06 | PASS |
| dense | - | mlp.shared_expert.down_proj.weight | 2048x512 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 1.000000000 | 2.772e-07 | 6.109e-07 | PASS |
| dense | - | mlp.shared_expert.gate_proj.weight | 512x2048 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 0.999999940 | 4.441e-07 | 1.788e-06 | PASS |
| dense | - | mlp.shared_expert.up_proj.weight | 512x2048 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 1.000000000 | 4.379e-07 | 1.550e-06 | PASS |
| dense | - | self_attn.k_proj.weight | 512x2048 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 1.000000119 | 4.386e-07 | 1.550e-06 | PASS |
| dense | - | self_attn.o_proj.weight | 2048x4096 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 0.999999940 | 5.845e-07 | 3.815e-06 | PASS |
| dense | - | self_attn.q_proj.weight | 8192x2048 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 0.999999881 | 4.562e-07 | 2.205e-06 | PASS |
| dense | - | self_attn.v_proj.weight | 512x2048 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 1.000000000 | 4.425e-07 | 1.907e-06 | PASS |
| dense | - | mlp.shared_expert.down_proj.weight | 2048x512 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 1.000000000 | 2.831e-07 | 7.153e-07 | PASS |
| dense | - | mlp.shared_expert.gate_proj.weight | 512x2048 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 1.000000119 | 4.882e-07 | 1.222e-06 | PASS |
| dense | - | mlp.shared_expert.up_proj.weight | 512x2048 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 1.000000000 | 4.707e-07 | 1.669e-06 | PASS |
| dense | - | self_attn.k_proj.weight | 512x2048 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 1.000000000 | 4.750e-07 | 2.503e-06 | PASS |
| dense | - | self_attn.o_proj.weight | 2048x4096 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 1.000000000 | 6.319e-07 | 4.768e-06 | PASS |
| dense | - | self_attn.q_proj.weight | 8192x2048 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 1.000000000 | 4.604e-07 | 2.086e-06 | PASS |
| dense | - | self_attn.v_proj.weight | 512x2048 | k=8 L=8 n_lut=1024 | W=8 SK=1 | 1.000000000 | 4.340e-07 | 2.950e-06 | PASS |
| fused MoE | 0 | rate 2.0 | top8 x 2048/+1024->512 | k=4 L=10 n_lut=128 | Wgu=8 Wdn=8 | 0.999999881 | 5.299e-07 | 8.345e-07 | PASS |
| fused MoE | 0 | rate 2.5 | top8 x 2048/+1024->512 | k=5 L=9 n_lut=1024 | Wgu=8 Wdn=8 | 1.000000000 | 4.692e-07 | 6.743e-07 | PASS |
| fused MoE | 0 | rate 3.0 | top8 x 2048/+1024->512 | k=6 L=8 n_lut=1024 | Wgu=8 Wdn=8 | 1.000000000 | 5.315e-07 | 1.431e-06 | PASS |
| fused MoE | 2 | rate 2.0 | top8 x 2048/+1024->512 | k=4 L=10 n_lut=128 | Wgu=8 Wdn=8 | 1.000000000 | 5.884e-07 | 4.470e-07 | PASS |
| fused MoE | 2 | rate 2.5 | top8 x 2048/+1024->512 | k=5 L=9 n_lut=1024 | Wgu=8 Wdn=8 | 1.000000119 | 5.524e-07 | 5.066e-07 | PASS |
| fused MoE | 2 | rate 3.0 | top8 x 2048/+1024->512 | k=6 L=8 n_lut=1024 | Wgu=8 Wdn=8 | 1.000000000 | 5.428e-07 | 8.643e-07 | PASS |
| fused MoE | 3 | rate 2.0 | top8 x 2048/+1024->512 | k=4 L=10 n_lut=128 | Wgu=8 Wdn=8 | 0.999999940 | 5.780e-07 | 4.768e-07 | PASS |
| fused MoE | 3 | rate 2.5 | top8 x 2048/+1024->512 | k=5 L=9 n_lut=1024 | Wgu=8 Wdn=8 | 1.000000000 | 6.484e-07 | 6.557e-07 | PASS |
| fused MoE | 3 | rate 3.0 | top8 x 2048/+1024->512 | k=6 L=8 n_lut=1024 | Wgu=8 Wdn=8 | 1.000000000 | 5.636e-07 | 8.345e-07 | PASS |
| fused MoE | 39 | rate 2.0 | top8 x 2048/+1024->512 | k=4 L=10 n_lut=128 | Wgu=8 Wdn=8 | 1.000000000 | 5.523e-07 | 4.936e-07 | PASS |
| fused MoE | 39 | rate 2.5 | top8 x 2048/+1024->512 | k=5 L=9 n_lut=1024 | Wgu=8 Wdn=8 | 1.000000119 | 5.068e-07 | 7.749e-07 | PASS |
| fused MoE | 39 | rate 3.0 | top8 x 2048/+1024->512 | k=6 L=8 n_lut=1024 | Wgu=8 Wdn=8 | 1.000000119 | 6.170e-07 | 3.099e-06 | PASS |

### Step 1 — gemv_col256 HIP compile resource audit (0 priv / 0 VGPR spills / 0 SGPR spills)

| compile label | WELQ_LOGN | functions | max VGPR | max priv | max VGPR spills | max SGPR spills | zero_spills_priv |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gemv_logn7 | 7 | 109 | 117 | 0 | 0 | 0 | True |
| gemv_logn10 | 10 | 117 | 142 | 0 | 0 | 0 | True |

### Step 2 — full Mia-11 compact Engram caches built from frozen inputs (BF16 base rows; NF4 decoded from packed v118 Engram file)

| conversations | sequence tokens (all) | padded tokens | batches | ngram ids | unique rows | table bytes (each) | LUT bytes | BF16 dir | NF4 dir | source file | wall s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 160 | 215,062 | 223,977 | 21 | 3,583,632 | 1,265,868 | 324,062,208 | 640,014,336 | /dev/shm/engram_compact_full_bf16 | /dev/shm/engram_compact_full_nf4 | exp_opt118/work/welq_qwen4_35b_12gb_v118/engram_had128_nf4.bin | 18.9 |

### Step 2 — cached-hidden smoke check: v118 + BF16 lm_head vs INT6 lm_head (24 conv / 15,766 tokens)

| lm_head | bytes | KL nats/token | Top-1 % | ΔPPL % | score wall s |
| --- | --- | --- | --- | --- | --- |
| v118 + BF16 lm_head | 1,017,118,720 | 0.083882 | 93.4162 | -1.2121 | 4.33 |
| v118 + INT6 lm_head | 381,916,160 | 0.084489 | 93.4099 | -1.2642 | 3.81 |
| delta (INT6 vs BF16 lm_head) | - | 0.000607 | -0.0063 | - | 9.05 |

### Step 2 — full Mia-11 head-to-head (160 conversations, 116,007 Qwen4-tokenizer assistant tokens, all 11 domains; ΔKL % = 100*(Mia KL - WELQ KL)/Mia KL, positive = WELQ lower; ΔTop-1 pp = WELQ - Mia)

| Domain | Assistant Tokens | BF16 PPL | Mia EXL3 v2 PPL | WELQ v118 PPL | Mia KL ↓ | WELQ KL ↓ | ΔKL % | Mia Top-1 ↑ | WELQ Top-1 ↑ | ΔTop-1 pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tools (Parallel) | 6,891 | 2.5869 | 2.4192 | 2.3977 | 0.105772 | 0.099682 | 5.758 | 93.063 | 93.121 | 0.058 |
| Tools (Single) | 9,266 | 2.3945 | 2.2941 | 2.2726 | 0.099739 | 0.092520 | 7.237 | 93.525 | 93.827 | 0.302 |
| Code Generation | 12,754 | 1.8344 | 1.7929 | 1.8256 | 0.042436 | 0.042850 | -0.976 | 94.825 | 95.029 | 0.204 |
| Mathematics | 11,109 | 1.7791 | 1.7688 | 1.7689 | 0.096502 | 0.088606 | 8.183 | 94.554 | 95.112 | 0.558 |
| Code Editing | 12,349 | 1.8201 | 1.7864 | 1.8057 | 0.043307 | 0.041938 | 3.159 | 94.996 | 94.923 | -0.073 |
| Tools (Multi-Step) | 9,367 | 1.9384 | 1.9002 | 1.8497 | 0.052735 | 0.050512 | 4.215 | 96.765 | 97.043 | 0.278 |
| General Chat | 9,606 | 2.6141 | 2.5905 | 2.7034 | 0.106208 | 0.103025 | 2.997 | 90.631 | 90.745 | 0.115 |
| Tools (No-Call) | 15,673 | 1.9820 | 1.9780 | 1.9842 | 0.069961 | 0.059213 | 15.363 | 92.720 | 93.058 | 0.338 |
| Multi-Turn Chat | 15,927 | 2.6565 | 2.6871 | 2.6839 | 0.092080 | 0.085840 | 6.777 | 90.413 | 90.902 | 0.490 |
| Agentic Coding | 10,422 | 2.0862 | 2.1479 | 2.2241 | 0.197408 | 0.228580 | -15.791 | 90.750 | 89.733 | -1.017 |
| Short Chat | 2,643 | 3.3723 | 3.4117 | 3.3812 | 0.114934 | 0.103981 | 9.530 | 88.422 | 89.065 | 0.643 |
| Overall | 116,007 | 2.1493 | 2.1266 | 2.1402 | 0.088267 | 0.086271 | 2.261 | 93.016 | 93.180 | 0.164 |

### Step 2 — exact domain win tallies vs Mia EXL3-v2-12GB

| metric | tally | detail |
| --- | --- | --- |
| domain KL wins (/11) | 9/11 | gate >= 8/11: PASS |
| domain Top-1 wins (/11) | 9/11 | per-domain WELQ Top-1 > Mia Top-1 |
| Overall KL | lower | WELQ 0.086271 vs Mia 0.088267 (+2.261% lower) |
| Overall Top-1 | win | WELQ 93.180% vs Mia 93.016% (+0.164 pp) |

### Step 2 — smoke Mia-11 comparison (24 conversations, 15,766 Qwen4 assistant tokens; Mia/Teacher are read-only exp115 records)

| model | KL nats/token | Top-1 % | ΔPPL % | BF16 PPL | Quant PPL |
| --- | --- | --- | --- | --- | --- |
| BF16 Teacher (exp115 ref) | 0.000000 | 100.000 | 0.000 | 2.1500 | 2.1500 |
| Mia EXL3-v2-12GB (exp115 ref) | 0.091463 | 93.048 | -0.428 | 2.1500 | 2.1407 |
| WELQ-Qwen4-35B-12GB v118 (exp118) | 0.084489 | 93.410 | -1.264 | 2.1500 | 2.1228 |

### Step 2 — final release gate evaluation (honest PASS/FAIL from recorded results)

| gate | threshold | measured | status |
| --- | --- | --- | --- |
| GPU text excl. lm_head <= Mia | <= 10,896,089,104 B | 10,894,110,720 B | PASS |
| GPU text incl. lm_head <= Mia | <= 11,278,009,364 B | 11,276,026,880 B | PASS |
| Engram file <= Mia | <= 10,560,240,920 B | 10,560,236,544 B | PASS |
| lm_head file <= Mia ceiling | <= 381,920,260 B | 381,916,160 B | PASS |
| lm_head Top-1 gate (Step0 smoke) | >= 99.5% | 99.2135% | FAIL (honest) |
| 40/40 layers bit_error == 0.0 | all zero | True | PASS |
| 40/40 layers repack equality + coverage | all true | True | PASS |
| zero eval-manifest leakage (cal512) | all disjoint + hash parity | True | PASS |
| HIP kernel spills/priv audit | 0 priv / 0 spillV / 0 spillS | 226 funcs all zero | PASS |
| HIP dense+MoE parity L0,L2,L3,L39 | cos>=0.999999, rel<=1e-5 | 26 dense + 12 MoE PASS | PASS |
| smoke cached-hidden lm_head check wall | <= 30 s | 9.05 s | PASS |
| smoke lm_head INT6 vs BF16 ΔKL | <= 0.0015 | 0.000607 | PASS |
| Overall KL strictly lower than Mia | < Mia 0.088267 | 0.086271 (2.26% lower) | PASS |
| Overall KL lower than Mia (gate >=10%) | >= 10% lower (Mia 0.088267) | 0.086271 (2.26% lower) | FAIL |
| Overall KL lower than Mia (target >=15%) | >= 15% lower | 2.26% lower | FAIL |
| Overall Top-1 win vs Mia | > 93.016% | 93.180% (+0.164 pp) | PASS |
| Domain KL wins vs Mia | >= 8/11 | 9/11 | PASS |

### Frozen provenance and protected checkpoint checks

| item | value |
| --- | --- |
| Mia-11 manifest SHA256 | 8a43b3edbbad552f404c03d0927205f63a45a5ecf4a39e60740d6535f97bd35e |
| Mia-11 data SHA256 | 62ac5bd09400e710fe950d00eb1107042362ea2ee1ec28a4208ed85cc83f7793 |
| cal512 reuse file SHA256 | 118b9b8d450167bf793cd7bcd2d3161752280e225a519655a45f51363051d775 |
| cal512 leakage flags | all true (prompt/row/shingle/substring/dataset) |
| protected md5 #1 | exp_opt/exp_opt113/work/welq_col256_v113.pt: 92dadb945c5f714ed405a3332179406d unchanged=True |
| protected md5 #2 | exp_opt/exp_opt95/work/welq_sphere_v95.pt: d61571d4b6bd044944ffb57624b7d65d unchanged=True |

## Files

- `exp_opt118/scripts/make_tables118.py` — this generator (all README tables come from `exp_opt118/results/*.jsonl`).
- `exp_opt118/scripts/step0_budget118.py`, `step0_spine118.py`, `step0_lmhead118.py`, `step0_lmhead_finalize118.py`, `lmhead_trials118.py`, `lmhead_trials2_118.py` — Step 0.
- `exp_opt118/scripts/build_engram118.py`, `build_layers118.py`, `capture118.py`, `packed118.py`, `qwen4_packed118.py`, `finalize_ckpt118.py` — Step 1 build and integrity.
- `exp_opt118/scripts/kernel_parity118.py`, `audit_kernels118.py` — native HIP parity + resource audit.
- `exp_opt118/scripts/build_eval_engram118.py`, `eval_packed118.py`, `eval_mia118.py`, `quick_lmhead_check118.py` — Step 2 evaluation.
- `exp_opt118/results/` — machine-readable JSONL source records.
- `exp_opt118/work/welq_qwen4_35b_12gb_v118/` — 40 packed `layer_00.pt..layer_39.pt`, `embed_tokens.bin`, `fixed_text.pt`, `lm_head_int6.bin`, `engram_had128_nf4.bin` (symlink to `exp_opt118/work_repo/`), metadata/progress.
