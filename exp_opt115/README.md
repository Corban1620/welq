# exp115 — Phase 4B: streaming Qwen4 BF16 evaluator, Mia 12GB baseline, cal256_qwen4, and L0-L3 WELQ-Col256 pilot

ALL Markdown tables in this file are generated exclusively by `exp_opt115/scripts/make_tables115.py` from `exp_opt115/results/*.jsonl` with hard assertions (exact cell parity by Markdown round-trip, `bit_error == 0.0` for every quantization record, 0 priv / 0 VGPR spills / 0 SGPR spills across every audited kernel, exact byte-budget compliance, zero MANIFEST prompt/row/dataset leakage, and frozen eval-manifest hashes). Protected checkpoints `welq_col256_v113.pt`, `welq_sphere_v95.pt`, and Stock EXL3 Qwen3-8B were not touched. Existing q4_35b engine/model and the vendor checkout were used read-only.

## Verdict (honest)

- **Step 0**: 2.0-bpw dense fast path (k=4 nibble-aligned, 256 B / 128-entry LUT) reaches **297.00 GB/s GateUp / 256.19 GB/s Down** with parity `cos >= 0.999999`, `rel_L2 <= 1e-5`, and 0 spills/priv across all audited kernels. Qwen4 runtime/tokenizer verified; pure-PyTorch GDN fallback works; tiny streaming BF16 equivalence is bit-exact (hidden and logprob max|diff| = 0.0).
- **Step 1**: streaming BF16 evaluator peak VRAM **7.204 GiB <= 12 GiB**, smoke runtime 221.9 s; full 112,166-token projection 1578.7 s (26.3 min) > 15 min threshold, so the smoke baseline was locked and BF16 logprobs cached at `exp_opt115/work/tcache_qwen4_smoke`. Mia EXL3-v2-12GB via the existing q4_35b ExLlamaV3 runtime scores KL **0.0915**, Top-1 **93.05%**, ΔPPL **-0.43%** on the Qwen4-tokenizer 15,766-token smoke set (KL/Top-1/ΔPPL sanity gates PASS). The q4_35b ExLlamaV3 full-sequence forward peaks at **12.649 GiB** allocated (model weights 9.883 GiB; full-vocabulary logits [T,248320] plus engine workspace account for the rest); the <=12 GiB streaming evaluator gate is met by the BF16 streaming model at **7.204 GiB**, not by the third-party ExLlama engine's peak allocation. The same Qwen4 official tokenizer yields 15,766 assistant tokens vs 15,239 canonical tokens on the same 24 conversations; canonical counts are logged, manifest not overwritten.
- **Step 2 calibration**: zero-leakage `cal256_qwen4` = 256 × 1024 tokens (C4 128 / FineWeb-Edu 48 / WikiText-2-train 48 / CodeAlpaca 32; all prompt/row/dataset disjointness assertions pass). Live L0-L3 Hessians captured on BF16 teacher with per-expert routed hit counts (all top-8 assignments accounted; rare/zero-hit experts regularized). BF16 Hessians are summed on `cal256_qwen4`; sequential quantized-error replay was not run (limitation stated honestly).
- **Step 2 pilot**: Match routes 1024 experts at 2.0 bpw (L=10, 128-entry LUT) and all dense quantized linear tensors (GDN / QSA+indexer / shared experts / HyperConnections) at 3.0 bpw (1024-entry LUT), chosen so one full layer meets the <=180 s gate; OptMix upgrades **455** highest-hit experts (whole expert gate/up/down) to 2.5 bpw with L=10 while staying strictly inside the exact Mia L0-L3 byte budget including 4.125-bpw WELQ INT4 Engram. All quantization records assert `bit_error == 0.0`.
- **Engram**: WELQ exact per-row symmetric INT4 128-dim + fp16 scale = 66 B/row = 4.125 bpw = **10560236544 B** (9.8350 GiB), strictly below Mia stored payload (10560240920 B) and file size (10560262040 B).
- **Evaluation gates**: see the head-to-head table. WELQ-L0_3-Match with WELQ INT4 Engram: KL 0.035130, Top-1 95.928%, ΔPPL +0.013%. WELQ-L0_3-OptMix: KL 0.032429, Top-1 96.429%, ΔPPL -0.408%. WELQ INT4 Engram alone: KL 0.017806, Top-1 97.355%, ΔPPL +0.618%. The Mia head-to-head row is the available Mia full-model 12GB baseline (isolated Mia L0-L3 swap baseline was not extracted; this is reported explicitly rather than fabricated).

## Method notes

- Reusable code: `welq/models/qwen4_stream.py` (<=12 GB BF16 streaming evaluator, compact Engram cache support, WELQ INT4 Engram, per-layer override safetensors), `welq/quant/exl3_dequant.py` (thin adapter for the existing q4_35b patched ExLlamaV3 Qwen4 runtime; no custom EXL3 engine), `welq/quant/moe_quant.py` (batched E_batch WELQ-Col256 expert/dense solver: block-WHT 2048/512 + row WHT128, two-sided Sinkhorn, one-pass block-LDLQ initialization, P4aB16 full-H BCD with per-expert fixed-RMS checkpoint, ridge-free `su_eff` refit, exact grid snap and lane packing with `bit_error==0`), `welq/kernels/gemv_col256.hip` (2.0-bpw LOGN7 fast path), `welq/eval/{qwen4_chat.py,chat_kl_bench.py}` (official Qwen4 tokenizer/mask and ExLlamaV3/Qwen4 streaming backends).
- Data: frozen `welq/eval/MANIFEST.json` (SHA256 `8a43b3...`) and `data/mia11_full.jsonl` were not modified. `cal256_qwen4` window prompt hashes, source-row hashes and dataset IDs were asserted disjoint from MANIFEST. Calibration uses only C4-train/FineWeb-Edu/WikiText-2-train/CodeAlpaca, while MANIFEST eval sources are separate public datasets (all source-row/prompt hashes asserted disjoint).
- Expert Hessians (cal256_qwen4 sums, 262,144 tokens): gate/up uses `H_eff = (1-w) H_q_mean + w H_layer_mean`, `w = 2048/(n_tok+2048)`, `n_prior=2048`; a zero-hit expert (L2) falls back to `H_layer_mean`. Down uses exact routed `H_down_mean + (global_down_mean_diag / max(n_tok,1)) I`, so a zero-hit expert receives the isotropic floor. Dense tensors use their captured mean input covariance with `1e-6` diagonal jitter.
- Match dense bitrate is 3.0 bpw because Mia's 5/6-bit EXL3 bitrates are outside the WELQ-Col256 supported set {2.0,2.5,3.0,3.5,4.0}; 3.0 bpw is the highest-throughput WELQ rate that keeps one full layer within the 180 s gate (4.0 bpw Viterbi transitions are ~10x slower in the locked kernel). Match per-family bytes are below Mia for every quantized family except the Engram family, where the WELQ ngram table itself is below Mia (10,560,236,544 B <= 10,560,240,920 B) while exact PLE projection tensors retained in BF16 add ~64 KB over Mia's stored PLE rows; the L0-L3 total is strictly below Mia. OptMix reallocates dense-family byte savings into routed experts (2.0->2.5 L=10): routed-expert family bytes exceed Mia's routed family by 89,444,352 B, but the exact L0-L3 total including Engram remains strictly <= Mia. Match one-layer quantization is 173.3-174.8 s (projected 40 layers 115.5-116.5 min, both inside the <=180 s/layer and <=2 h gates). OptMix upgrade passes add ~217-251 s/layer when implemented as a second 2.5-bpw L=10 pass over the 455 selected experts (projected 40 layers ~261-283 min); this incremental cost is reported honestly and is not hidden behind the Match timing.
- Known limitations: BF16 heavy evaluation uses the cached smoke subset; full 112k was not run. Sequential quantized-error Hessian replay was not implemented; Hessians are from BF16 teacher activations on cal256. Mia L0-L3-only isolated model was not extracted from the 12GB checkpoint; comparison uses the full Mia baseline and exact byte budgets.

---

### Environment audit (exp115 pre-flight)

| metric | value |
| --- | --- |
| disk free (external) | 208G (pre-flight; >=165G requirement) |
| RAM available / total | 24Gi / 31Gi |
| nproc | 28 |
| datasets | 5.2.0 |
| exllamav3 | MISSING |
| fla | MISSING |
| huggingface_hub | 2.6.0 |
| torch | 2.15.0+rocm10.2.0 |
| transformers | 5.27.0 |
| triton | 3.9.0 |

### Step 0 — 2.0-bpw dense fast path (k=4 nibble-aligned, 128-entry/256 B LUT, rotating cold-cache pool)

| shape | MxN | W | SK | LUT entries | L | us | GB/s | target GB/s | target pass | cos | rel_L2 | maxdiff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GateUp | 24576x4096 | 4 | 32 | 128 | 10 | 84.73 | 297.00 | 280 | True | 1.000000 | 2.847e-07 | 6.104e-05 |
| Down | 4096x12288 | 4 | 32 | 128 | 10 | 49.12 | 256.19 | 250 | True | 1.000000 | 3.321e-07 | 1.221e-04 |

### Step 0 — compiled kernel resource audit (all rows asserted 0 priv / 0 spills)

| kernel group | functions | priv | VGPR spills | SGPR spills | max VGPR |
| --- | --- | --- | --- | --- | --- |
| gemv | 117 | 0 | 0 | 0 | 142 |
| viterbi | 21 | 0 | 0 | 0 | 91 |

### Step 0 — Mia EXL3 v2 12GB exact L0-L3 allocation (band total = budget)

| family | declared bits | bytes | GiB | effective bpw |
| --- | --- | --- | --- | --- |
| Engram / ngram_embedding | 16 | 10602233112 | 9.8741 | 16.000 |
| GDN attn | 16,5 | 63836964 | 0.0595 | 10.506 |
| Gated Residual / HyperConnections | 16 | 67764224 | 0.0631 | 16.000 |
| MoE routed experts | 2 | 821047296 | 0.7647 | 2.039 |
| MoE shared experts | 16,5 | 7942192 | 0.0074 | 7.779 |
| QSA attn | 16,5 | 17083408 | 0.0159 | 8.683 |
| QSA indexer | 16,6 | 988932 | 0.0009 | 12.678 |
| routers | 16 | 4194304 | 0.0039 | 16.000 |
| L0-3 TOTAL |  | 11585090432 | 10.7895 | 10.652 |

### Step 0 — Mia EXL3 v2 12GB L4-L39 allocation

| family | declared bits | bytes | GiB | effective bpw |
| --- | --- | --- | --- | --- |
| GDN attn | 16,5 | 574532676 | 0.5351 | 10.506 |
| Gated Residual / HyperConnections | 16 | 609878016 | 0.5680 | 16.000 |
| MoE routed experts | 2 | 7389425664 | 6.8819 | 2.039 |
| MoE shared experts | 16,5 | 71479728 | 0.0666 | 7.779 |
| QSA attn | 16,5 | 153750672 | 0.1432 | 8.683 |
| QSA indexer | 16,6 | 8900388 | 0.0083 | 12.678 |
| routers | 16 | 37748736 | 0.0352 | 16.000 |

### Step 0 — Mia global budget summary

| item | bytes | GiB / bpw | note |
| --- | --- | --- | --- |
| GPU text excl. lm_head | 10896089104 | 10.1478 | <=10.15 GiB |
| GPU text incl. lm_head | 11278009364 | 10.5035 |  |
| lm_head | 381920260 | 6.0079 bpw | declared 6 |
| Engram file | 10560262040 | 9.8350 | file bpw 4.1250 |
| Engram stored payload | 10560240920 | 9.8350 | EXL3 ngram trellis |
| MTP | 455178792 | 0.4239 | eff 4.241 bpw |
| vision BF16 | 893142496 | 0.8318 |  |

### Step 0/1 — Qwen4 runtime and streaming equivalence

| check | status | detail |
| --- | --- | --- |
| Qwen4 tokenizer | ok | Qwen4Tokenizer len=248320 |
| Qwen4 config | ok | Qwen4MoeConfig |
| transformers native Qwen4 MoE | ok | pure-PyTorch GDN fallback (fla/causal_conv1d not installed) |
| GDN torch_chunk_gated_delta_rule | ok | T=1024 heads 16->32 228634 tok/s |
| q4_35b patched ExLlamaV3 Mia | ok | load 3.9s, VRAM 9.883 GiB |
| streaming BF16 tiny equivalence | PASS | max_abs_diff=0.0 cos=1.000007 logprob_diff=0.0 |
| Qwen4 smoke tokenization | locked | 24 convs: canonical 15239 vs Qwen4 official 15766 assistant tokens |

### Step 1 — BF16 streaming vs Mia EXL3 v2 12GB baseline on frozen Mia-11 --smoke (Qwen4 tokenizer 15,766 tokens)

| model | backend | scored tokens | KL nats/tok | Top-1 % | BF16 PPL | model PPL | ΔPPL % | peak VRAM GiB | runtime s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen4_bf16 | qwen4_stream | 15766 | 0.000000 | 100.000 | 2.1500 | 2.1500 | 0.000 | 7.204 | 221.9 |
| mia_exl3_12gb | exllamav3 | 15766 | 0.091463 | 93.048 | 2.1500 | 2.1407 | -0.428 | 12.649 | 31.2 |

### Step 2 — cal256_qwen4 composition and per-expert routed hit counts (zero MANIFEST leakage)

| layer | tokens | top-8 assignments | hits min | hits p10 | hits median | hits mean | hits max | zero-hit experts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L0 | 262144 | 2097152 | 13 | 1390.5 | 5401.0 | 8192.0 | 38114 | 0 |
| L1 | 262144 | 2097152 | 11 | 1043.0 | 5108.0 | 8192.0 | 47467 | 0 |
| L2 | 262144 | 2097152 | 0 | 952.0 | 4733.0 | 8192.0 | 61063 | 1 |
| L3 | 262144 | 2097152 | 1 | 907.0 | 4317.0 | 8192.0 | 60777 | 0 |

### Step 2 — calibration set provenance

| property | value |
| --- | --- |
| shape | 256x1024 |
| total tokens | 262144 |
| composition | {"C4-train": 128, "CodeAlpaca": 32, "FineWeb-Edu": 48, "WikiText-2-train": 48} |
| manifest prompt-hash disjoint | True |
| manifest row-hash disjoint | True |
| source dataset disjoint | True |
| MANIFEST prompt hashes | 160 |
| cal window hashes | 256 |

### Step 2 — Engram byte budget: WELQ INT4 vs Mia 4.125-bpw ngram trellis

| format | bytes | GiB | bpw | B/row | <= Mia stored | cal-row SQNR dB / RMS % |
| --- | --- | --- | --- | --- | --- | --- |
| WELQ exact per-row INT4 128-dim + fp16 scale | 10560236544 | 9.8350 | 4.1250 | 66 | True | 18.619 / 11.724 |
| Mia EXL3 ngram trellis stored payload | 10560240920 | 9.8350 | 4.1250 | n/a (packed) | reference | n/a |
| Mia Engram file incl. metadata | 10560262040 | 9.8350 | 4.1250 | n/a | budget ceiling | n/a |

### Step 2 — L0-L3 pilot exact byte budget (all numbers from JSONL; asserted <= Mia exact L0-L3)

| pilot | dense bpw | routed expert bpw | 2.5/L10 experts | total bytes | Mia exact bytes | slack bytes | dense bytes | expert bytes | Engram bytes | exact non-overridden bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WELQ-L0_3-Match | 3.0 | 2.0 | 0 | 11495560600 | 11585090432 | 89529832 | 66379264 | 821035008 | 10560236544 | 47909784 |
| WELQ-L0_3-OptMix | 3.0 | 2.0 + 2.5 (L=10) | 455 | 11585017240 | 11585090432 | 73192 | 66379264 | 910491648 | 10560236544 | 47909784 |

### Step 2 — L0-L3 exact per-family byte budget: WELQ Match/OptMix vs Mia exact family budget

| family | Mia exact bytes | WELQ Match bytes | Match eff bpw | Match <= Mia | WELQ OptMix bytes | OptMix eff bpw | OptMix <= Mia |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Engram / ngram_embedding | 10602233112 | 10602294552 | 4.1372 | False | 10602294552 | 4.1372 | False |
| GDN attn | 63836964 | 38868096 | 3.0739 | True | 38868096 | 3.0739 | True |
| Gated Residual / HyperConnections | 67764224 | 13508608 | 3.1896 | True | 13508608 | 3.1896 | True |
| MoE routed experts | 821047296 | 821035008 | 2.0391 | True | 910491648 | 2.2612 | False |
| MoE shared experts | 7942192 | 4796416 | 3.0475 | True | 4796416 | 3.0475 | True |
| QSA attn | 17083408 | 10267648 | 3.0129 | True | 10267648 | 3.0129 | True |
| QSA indexer | 988932 | 595968 | 3.6368 | True | 595968 | 3.6368 | True |
| routers | 4194304 | 4194304 | 16.0000 | True | 4194304 | 16.0000 | True |
| TOTAL | 11585090432 | 11495560600 |  | True | 11585017240 |  | True |

### Step 2 — per-layer quantization time, bytes, bit_error and projected 40-layer time

| pilot | layer | stored bytes (quantized tensors) | wall s | projected 40-layer s | projected 40-layer min | bit_error |
| --- | --- | --- | --- | --- | --- | --- |
| match | L0 | 222295040 | 173.3 | 6932.0 | 115.5 | 0.0000 |
| match | L1 | 222295040 | 174.1 | 6964.0 | 116.1 | 0.0000 |
| match | L2 | 222295040 | 174.1 | 6964.0 | 116.1 | 0.0000 |
| match | L3 | 220529152 | 174.8 | 6992.0 | 116.5 | 0.0000 |
| optmix | L0 | 245888000 | 420.8 | 16832.0 | 280.5 | 0.0000 |
| optmix | L1 | 246477824 | 424.6 | 16984.0 | 283.1 | 0.0000 |
| optmix | L2 | 243135488 | 391.3 | 15652.0 | 260.9 | 0.0000 |
| optmix | L3 | 241369600 | 392.2 | 15688.0 | 261.5 | 0.0000 |

### Step 2 — L0-L3 per-layer output SQNR / RMS% vs BF16 teacher (cal batch, sequential swap)

| pilot | layer | output SQNR dB | output RMS % | max abs diff |
| --- | --- | --- | --- | --- |
| match | L0 | 22.235 | 7.731 | 0.2207 |
| match | L1 | 22.056 | 7.892 | 0.2197 |
| match | L2 | 21.049 | 8.862 | 0.2500 |
| match | L3 | 20.010 | 9.989 | 0.2461 |
| optmix | L0 | 24.477 | 5.973 | 0.2246 |
| optmix | L1 | 24.267 | 6.118 | 0.2227 |
| optmix | L2 | 23.191 | 6.926 | 0.2207 |
| optmix | L3 | 22.090 | 7.862 | 0.2246 |

### Step 2 — L0-L3 pilot head-to-head on Mia-11 --smoke (Qwen4 tokenizer 15,766 tokens)

| pilot / model | backend | L0-3 exact bytes | L0/L1/L2/L3 output SQNR dB | KL nats/tok | Top-1 % | model PPL | ΔPPL % | peak VRAM GiB | eval runtime s | mean quant s/layer | projected 40-layer s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen4_bf16 | qwen4_stream | n/a | n/a | 0.000000 | 100.000 | 2.1500 | 0.000 | 7.204 | 221.9 | n/a | n/a |
| mia_exl3_12gb | exllamav3 | n/a | n/a | 0.091463 | 93.048 | 2.1407 | -0.428 | 12.649 | 31.2 | n/a | n/a |
| qwen4_bf16_engram_int4 | qwen4_stream | n/a | n/a | 0.017806 | 97.355 | 2.1632 | 0.618 | 7.204 | 171.7 | n/a | n/a |
| welq_l0_3_match_engram_int4 | qwen4_stream | 11495560600 | 22.23/22.06/21.05/20.01 | 0.035130 | 95.928 | 2.1502 | 0.013 | 7.204 | 173.4 | 174.1 | 6963.0 |
| welq_l0_3_optmix_engram_int4 | qwen4_stream | 11585017240 | 24.48/24.27/23.19/22.09 | 0.032429 | 96.429 | 2.1412 | -0.408 | 7.204 | 166.7 | 407.2 | 16289.0 |

### Step 2 — per-layer stored bytes (quantized tensors, excluding Engram/PLE exact bytes)

| pilot | layer | dense bytes | routed expert bytes | total quantized bytes |
| --- | --- | --- | --- | --- |
| match | L0 | 17036288 | 205258752 | 222295040 |
| match | L1 | 17036288 | 205258752 | 222295040 |
| match | L2 | 17036288 | 205258752 | 222295040 |
| match | L3 | 15270400 | 205258752 | 220529152 |
| optmix | L0 | 17036288 | 228851712 | 245888000 |
| optmix | L1 | 17036288 | 229441536 | 246477824 |
| optmix | L2 | 17036288 | 226099200 | 243135488 |
| optmix | L3 | 15270400 | 226099200 | 241369600 |
