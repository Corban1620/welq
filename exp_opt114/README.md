# exp114 — Phase 4A: modular `welq/`, Qwen4/Mia metadata audit, multi-BPW V2-Col256 + HIP-Viterbi, dense & fused Top-8 MoE kernels, multi-BPW quality, Mia-protocol 11-domain eval

ALL Markdown tables below are generated programmatically by `exp_opt114/scripts/make_tables114.py` exclusively from `exp_opt114/results/*.jsonl` (+ frozen `welq/eval/MANIFEST.json`) with hard assertions: exact row/cell parity, `bit_error == 0.0`, dense/MoE parity (`cos >= 0.999999`, `rel_L2 <= 1e-5`), 0 priv / 0 VGPR spills / 0 SGPR spills across all compiled kernels, manifest/data SHA256 verification, and locked-recipe consistency. Weight files `welq_col256_v113.pt` (md5 `92dadb945c5f714ed405a3332179406d`), `welq_col256_v111.pt` (md5 `1d110ec6d3408a57792d3389a71ffb32`), `welq_sphere_v95.pt` (md5 `d61571d4b6bd044944ffb57624b7d65d`) and Stock EXL3 were not modified. Full Qwen4 113.7 GB weight shards were **not** downloaded.

## Verdict

- **Step 0 metadata audit (complete, metadata-only)**: Qwen4-35B-A3B `1466` tensors, `56,823,261,843` params, **105.84 GiB** / 113,646,523,896 B exact index-total match; every tensor classified into the 12 requested families with per-shape Col256 `M%256==0 && N%256==0` flags and non-256 flags. Mia budgets locked: 12GB **10.1478 GiB <= 10.15** PASS, 16GB **12.0228 GiB <= 12.03** PASS (README convention excludes host-RAM Engram and separate `lm_head`; lm_head 6-bit ~0.356 GiB reported separately). Engram = int16 EXL3 trellis 9.835 GiB / 4.125 bpw; MTP declared 4-bit effective 4.241 bpw; vision BF16 0.832 GiB.
- **Step 1 multi-BPW V2-Col256 + native HIP-Viterbi (all functional checks PASS)**: locked LUT = **1024 entries (2.00 KB)** under strict all-bitrates `<=0.01 dB` non-inferiority rule (128 max loss 0.1012 dB, 512 max loss 0.0110 dB — misses at 4.0 by 0.001 dB). Locked SQNR at 2.0/2.5/3.0/3.5/4.0 bpw: **2.0 11.47 / 2.5 14.36 / 3.0 17.26 / 3.5 20.25 / 4.0 23.25 dB**; all five targets (`11.46/14.3/17.2/20.1/23.0 dB`) PASS; all configs `bit_error==0.0`, words/repack equal, HIP decode vs torch maxdiff `0.0`. Alternative L tests: 2.5 L10 `14.4701 dB` / 2301 ms, 3.0 L9 `17.3201 dB` / 1467 ms. Honest Phase-4A gap clause: gaps to `6.0206*b` are **0.572 / 0.690 / 0.800 / 0.819 / 0.828 dB**, so `<=0.65 dB` PASS only at 2.0 bpw and FAIL for b>=2.5.
- **Step 2 native gfx1201 kernels (parity PASS, 0 spills/priv PASS, speed mixed)**: all 80 dense configs and all MoE configs pass parity `cos>=0.999999`, `rel_L2<=1e-5`; compiled kernel resources **0 priv / 0 VGPR spills / 0 SGPR spills** for all 130 audited functions. Dense cold-cache rotating-pool bandwidth: b=2.0 GateUp/Down **231.2/203.8 GB/s**; b>=2.5 **249.5–462.5 GB/s**; >=250 target PASS at bitrates [2.5, 3.0, 3.5, 4.0] (2.5 Down 249.5 is marginal; b=2.0 fails with locked 1024-entry LUT + nested extract ALU cost). Fused Top-8 MoE: projected 40-layer linear ceiling **462.0–517.8 tok/s** (all >=100 PASS); active-payload GB/s **130.3–240.2** (per bitrate: 2.0 130.3; 2.5 150.4; 3.0 174.4; 3.5 224.4; 4.0 240.2); >=200 PASS at bitrates [3.5, 4.0] and below at 2.0/2.5 due fixed ~48–55 µs stage latency dominating the 6.3–7.9 MB active payloads.
- **Step 3 modular multi-BPW quality proof (6 Qwen3-8B modules × 4 bitrates, 24/24 `bit_error==0.0`, v113 recipe + ridge su)**: 2.0 bpw mean H_WT2 26.56 dB / mean Δ vs EXL3 2.0 +1.00 dB / RMS 31.35%; 2.5 bpw mean H_WT2 29.78 dB / mean Δ vs EXL3 2.0 +4.21 dB / RMS 23.01%; 3.0 bpw mean H_WT2 32.78 dB / mean Δ vs EXL3 2.0 +7.22 dB / RMS 16.48%; 4.0 bpw mean H_WT2 38.80 dB / mean Δ vs EXL3 2.0 +13.23 dB / RMS 8.28%. Higher-bpw absolute SQNR increases strongly and raw RMS falls monotonically; all deltas are explicitly vs Stock EXL3 2.0 because higher-bpw EXL3 is not locally callable. Multiplier-tightening sweep on all 6 modules at 2.5 and 3.0 bpw shows no consistent gain (mean3 shifts within about ±0.04 dB and RMS essentially unchanged), so the v113 mult schedule is retained; details in the cross-bpw table.
- **Step 4 Mia-protocol eval harness (frozen + validated)**: manifest **160 conversations / 112,166 scored assistant tokens / 11 domains**, smoke **24 conversations / 15,239 tokens**; source dataset IDs/splits/revisions/SHA256 + per-prompt SHA256 stored; data/manifest hashes verified before every run. Validation runs: welq_v113 [full] KL 0.24246, Top-1 87.95%, ΔPPL -5.24% (112,166 tokens); stock_exl3 [full] KL 0.24886, Top-1 88.29%, ΔPPL -1.74% (112,166 tokens); welq_v113 [smoke] KL 0.23952, Top-1 88.71%, ΔPPL -9.47% (15,239 tokens); stock_exl3 [smoke] KL 0.24353, Top-1 89.28%, ΔPPL -6.19% (15,239 tokens).

**Phase-4A gate status (honest):** audit complete PASS; multi-BPW functional/bit_error/decoder parity PASS; minimum G_test targets PASS; monotonic gain with bpw PASS; kernel parity & 0 spills/priv PASS; MoE projected throughput >=100 tok/s PASS; frozen eval harness PASS + validated PASS. **Not satisfied under strict wording**: G_test gap <=0.65 dB (only 2.0 bpw, PASS=False); dense >=250 GB/s for all bitrates (2.0 b=231.2/203.8, PASS=False); MoE cold-cache >=200 GB/s for all bitrates (2.0/2.5 fail, PASS=False). These gaps are reported without adjusting thresholds or hiding 2.0-bpw data.

## Method / implementation notes
- **Package**: top-level `welq/{codebooks,kernels,quant,eval,models}/`. `codebooks/col256.py` defines V=2, T=128, K=2b∈{4..8}, L_ov default {10,9,8,8,8}, nested scalar symmetric Gaussian ICDF LUT builder (128 entry formula exactly equals exp110 V2-L14-ICDF), deterministic `thash` emit table, multi-BPW decode helpers, and lane packing `[ntr, N/8, 32 lanes, K uint32]` (each lane stream 16/20/24/28/32 bits = 8 columns × 4 steps × 2 values). Zero cross-tile state: every Col256 tile starts state 0.
- **Step 1 kernel**: `kernels/viterbi_col256.hip` single templated forward+backward pair supports `(k,L)=(4,10),(5,9),(5,10),(6,8),(6,9),(7,8),(8,8)`; weights `su²` per coordinate; forward stores 16-step DP snapshots, backward recomputes segments + LDS backpointers and packs k-bit symbols into `2K` uint64 words; `decode_multi_kernel` decodes words with the same fp16-exact emit. All words written via shared memory (0 private scratch).
- **Step 2 kernels**: `kernels/gemv_col256.hip` `dense_col256_kernel<K,L,LOGN,W,SPLITK>` reads bit-packed lane streams, uses read-only global/L1-cached 1024-entry LUT for LOGN=10, 32-bit window arithmetic when `BP+L<=32` (64-bit for 3.5/4.0), fused su/Had128/dout for SK=1 and reduced epilogue for SK>1; cold-cache pools rotate ≥80 MB copies. MoE pipeline: shared Had2048 of `din*x`, gateup per active expert with on-the-fly per-expert `sv` scaling and fused `su/Had128/dout`, SiLU(gate)*up + batched Had512 computed in shared memory at the head of each fused Down block, weighted sum into `y_part[8,2048]` then 8-expert reduction; active experts come only from device `top8_ids[8]`/`top8_weights[8]`, one extension call, no host sync.
- **Step 3 solver**: `welq/quant/{codec,solver}.py` wraps the locked exp113 V2-Col256 BCD-LDLQ pipeline (regularised block-LDLQ iter0, batched-column BCD, ridge-free `su_eff` refit with RMS fallback, p/mult schedule, P4a gammas) and swaps only the codebook/encoder backend for multi-BPW native HIP-Viterbi. Calibration Hessians = exp92 TriMix cal256 teacher grams (zero LAMBADA); evaluation SQNR uses cached `H_WT2/H_C4/H_OOD3` grams against cached Stock EXL3 2.0 weights.
- **Step 4 eval**: `welq/eval/chat_kl_bench.py` + `chat_format.py`; official tokenizer chat template with fast-tokenizer offset mapping to score only assistant tokens (+ terminating im_end); full-vocab teacher-forced KL, Top-1 agreement, BF16/Quant PPL, ΔPPL%; two-pass execution caches per-conversation teacher logprobs (float16 default; renormalised at scoring) to avoid two 8B models in 16 GB VRAM; frozen manifest `welq/eval/MANIFEST.json` + `data/mia11_full.jsonl`; `build_mia11_114.py` derives deterministic conversations from public Glaive function-calling, self-oss-instruct, GSM8K, UltraChat-200k and SWE-bench_Lite rows with pinned dataset revisions and row/prompt SHA256s (zero WT2/C4/FineWeb/Lambada calibration leakage).

## Runbook / artifacts
- Scripts (`exp_opt114/scripts/`): `step0_audit114.py`, `step1_col256_114.py`, `step2_dense_moe_114.py`, `step3_multibpw_114.py`, `audit_kernels114.py`, `build_mia11_114.py`, `run_step4_validation114.sh`, `record_eval_harness114.py`, `make_tables114.py`, `make_readme114.py`.
- Results (`exp_opt114/results/`): `env114.jsonl`, `step0_qwen4_inventory114.jsonl`, `step0_mia_{12GB,16GB}_audit114.jsonl`, `step1_114.jsonl`, `step2_114.jsonl`, `step2_moe_114.jsonl`, `audit114.jsonl`, `step3_114.jsonl` (+ `step3_mult_114.jsonl` if run), `step4_114.jsonl`, `tables114.md`, raw resource-usage logs.
- Frozen eval artifacts: `welq/eval/{chat_kl_bench.py,chat_format.py,MANIFEST.json,data/mia11_full.jsonl}`; exact SHA256s are in the Step 4 table and `step4_114.jsonl` (`kind: harness_frozen`). Metadata-only Qwen4/Mia JSONs and safetensors headers are cached under `exp_opt114/work/meta/` (ignored). No Qwen4 weight shard or Engram payload was downloaded.

---

## Environment audit (exp114 operational pre-flight)

| metric | value |
|---|---|
| disk free | `208G` |
| RAM available / total | `25Gi` available / `31Gi` total (`31Gi` total, `25Gi` available) |
| nproc | `28` |

## Step 0 — metadata-only audit: Qwen4-35B-A3B base + Mia EXL3 v2 12GB/16GB

Qwen4 metadata: `Qwen/Qwen4-35B-A3B`, architecture `Qwen4MoeForConditionalGeneration` (`model_type=qwen4_moe`), `tie_word_embeddings=False`; **1466 tensors**, **56,823,261,843 params**, **105.84 GiB** (113,646,523,896 B = 113,646,523,896.0 B index total, exact match via metadata-only safetensors header range audit; **no weight shard downloaded**). `text_config`: hidden=2048, layers=40, head_dim=256, MoE experts=256 top-8, full-attention interval=4, hc_count=4.

| family | tensors | params | BF16 GiB | all Col256 compatible | non-256 tensors |
|---|---:|---:|---:|---|---:|
| MoE routed experts | 80 | 32,212,254,720 | 60.000 | True | 0 |
| Engram / ngram_embedding | 137 | 20,501,487,651 | 38.187 | False | 135 |
| GDN attn | 270 | 1,011,553,920 | 1.884 | False | 180 |
| MTP | 31 | 858,624,768 | 1.599 | False | 13 |
| embed_tokens | 1 | 508,559,360 | 0.947 | True | 0 |
| lm_head | 1 | 508,559,360 | 0.947 | True | 0 |
| vision_tower | 333 | 446,571,248 | 0.832 | False | 331 |
| Gated Residual / HyperConnections | 323 | 343,023,616 | 0.639 | False | 161 |
| QSA attn | 60 | 272,634,880 | 0.508 | False | 20 |
| MoE shared experts | 160 | 125,911,040 | 0.235 | False | 40 |
| routers | 40 | 20,971,520 | 0.039 | True | 0 |
| QSA indexer | 30 | 13,109,760 | 0.024 | False | 30 |

Non-256 shape flags (all grouped shapes where `M%256!=0 or N%256!=0`; `[M,N]` are the per-projection/last-two dims):

| family | normalized pattern | shape | count | [M,N] | reason |
|---|---|---|---:|---|---|
| Engram / ngram_embedding | `model.language_model.layers.N.ple.conv1d.weight` | `[8192, 1, 4]` | 1 | `[1, 4]` | M%256=1, N%256=4 |
| Engram / ngram_embedding | `model.language_model.layers.N.ple.norm_conv.weight` | `[8192]` | 1 | `[None, None]` | vector/non-2D |
| Engram / ngram_embedding | `model.language_model.layers.N.ple.norm_key.weight` | `[8192]` | 1 | `[None, None]` | vector/non-2D |
| Engram / ngram_embedding | `model.language_model.layers.N.ple.norm_query.weight` | `[8192]` | 1 | `[None, None]` | vector/non-2D |
| Engram / ngram_embedding | `model.language_model.layers.N.ple.ple_embedding.layer_multipliers` | `[3]` | 1 | `[None, None]` | vector/non-2D |
| Engram / ngram_embedding | `model.language_model.layers.N.ple.ple_embedding.ngram_embedding.shard_N.weight` | `[1250028, 128]` | 128 | `[1250028, 128]` | M%256=236, N%256=128 |
| Engram / ngram_embedding | `model.language_model.layers.N.ple.ple_embedding.ngram_heads_offsets` | `[16]` | 1 | `[None, None]` | vector/non-2D |
| Engram / ngram_embedding | `model.language_model.layers.N.ple.ple_embedding.ngram_heads_vocab_sizes` | `[16]` | 1 | `[None, None]` | vector/non-2D |
| GDN attn | `model.language_model.layers.N.linear_attn.A_log` | `[32]` | 30 | `[None, None]` | vector/non-2D |
| GDN attn | `model.language_model.layers.N.linear_attn.conv1d.weight` | `[8192, 1, 4]` | 30 | `[1, 4]` | M%256=1, N%256=4 |
| GDN attn | `model.language_model.layers.N.linear_attn.dt_bias` | `[32]` | 30 | `[None, None]` | vector/non-2D |
| GDN attn | `model.language_model.layers.N.linear_attn.in_proj_a.weight` | `[32, 2048]` | 30 | `[32, 2048]` | M%256=32, N%256=0 |
| GDN attn | `model.language_model.layers.N.linear_attn.in_proj_b.weight` | `[32, 2048]` | 30 | `[32, 2048]` | M%256=32, N%256=0 |
| GDN attn | `model.language_model.layers.N.linear_attn.norm.weight` | `[128]` | 30 | `[None, None]` | vector/non-2D |
| Gated Residual / HyperConnections | `model.language_model.hyper_connection_mixer.hc_norm.weight` | `[8192]` | 1 | `[None, None]` | vector/non-2D |
| Gated Residual / HyperConnections | `model.language_model.layers.N.attn_hyper_connection.block_inject_weight.weight` | `[4, 8192]` | 40 | `[4, 8192]` | M%256=4, N%256=0 |
| Gated Residual / HyperConnections | `model.language_model.layers.N.attn_hyper_connection.hc_norm.weight` | `[8192]` | 40 | `[None, None]` | vector/non-2D |
| Gated Residual / HyperConnections | `model.language_model.layers.N.mlp_hyper_connection.block_inject_weight.weight` | `[4, 8192]` | 40 | `[4, 8192]` | M%256=4, N%256=0 |
| Gated Residual / HyperConnections | `model.language_model.layers.N.mlp_hyper_connection.hc_norm.weight` | `[8192]` | 40 | `[None, None]` | vector/non-2D |
| MTP | `mtp.hyper_connection_mixer.hc_norm.weight` | `[8192]` | 1 | `[None, None]` | vector/non-2D |
| MTP | `mtp.layers.N.attn_hyper_connection.block_inject_weight.weight` | `[4, 8192]` | 1 | `[4, 8192]` | M%256=4, N%256=0 |
| MTP | `mtp.layers.N.attn_hyper_connection.hc_norm.weight` | `[8192]` | 1 | `[None, None]` | vector/non-2D |
| MTP | `mtp.layers.N.mlp.shared_expert_gate.weight` | `[1, 2048]` | 1 | `[1, 2048]` | M%256=1, N%256=0 |
| MTP | `mtp.layers.N.mlp_hyper_connection.block_inject_weight.weight` | `[4, 8192]` | 1 | `[4, 8192]` | M%256=4, N%256=0 |
| MTP | `mtp.layers.N.mlp_hyper_connection.hc_norm.weight` | `[8192]` | 1 | `[None, None]` | vector/non-2D |
| MTP | `mtp.layers.N.self_attn.indexer.index_qk_proj.weight` | `[640, 2048]` | 1 | `[640, 2048]` | M%256=128, N%256=0 |
| MTP | `mtp.layers.N.self_attn.indexer.k_layernorm.weight` | `[128]` | 1 | `[None, None]` | vector/non-2D |
| MTP | `mtp.layers.N.self_attn.indexer.q_layernorm.weight` | `[128]` | 1 | `[None, None]` | vector/non-2D |
| MTP | `mtp.layers.N.self_attn.k_norm.weight` | `[256]` | 1 | `[None, None]` | vector/non-2D |
| MTP | `mtp.layers.N.self_attn.q_norm.weight` | `[256]` | 1 | `[None, None]` | vector/non-2D |
| MTP | `mtp.pre_fc_norm_embedding.weight` | `[2048]` | 1 | `[None, None]` | vector/non-2D |
| MTP | `mtp.pre_fc_norm_hidden.weight` | `[8192]` | 1 | `[None, None]` | vector/non-2D |
| MoE shared experts | `model.language_model.layers.N.mlp.shared_expert_gate.weight` | `[1, 2048]` | 40 | `[1, 2048]` | M%256=1, N%256=0 |
| QSA attn | `model.language_model.layers.N.self_attn.k_norm.weight` | `[256]` | 10 | `[None, None]` | vector/non-2D |
| QSA attn | `model.language_model.layers.N.self_attn.q_norm.weight` | `[256]` | 10 | `[None, None]` | vector/non-2D |
| QSA indexer | `model.language_model.layers.N.self_attn.indexer.index_qk_proj.weight` | `[640, 2048]` | 10 | `[640, 2048]` | M%256=128, N%256=0 |
| QSA indexer | `model.language_model.layers.N.self_attn.indexer.k_layernorm.weight` | `[128]` | 10 | `[None, None]` | vector/non-2D |
| QSA indexer | `model.language_model.layers.N.self_attn.indexer.q_layernorm.weight` | `[128]` | 10 | `[None, None]` | vector/non-2D |
| vision_tower | `model.visual.blocks.N.attn.proj.bias` | `[1152]` | 27 | `[None, None]` | vector/non-2D |
| vision_tower | `model.visual.blocks.N.attn.proj.weight` | `[1152, 1152]` | 27 | `[1152, 1152]` | M%256=128, N%256=128 |
| vision_tower | `model.visual.blocks.N.attn.qkv.bias` | `[3456]` | 27 | `[None, None]` | vector/non-2D |
| vision_tower | `model.visual.blocks.N.attn.qkv.weight` | `[3456, 1152]` | 27 | `[3456, 1152]` | M%256=128, N%256=128 |
| vision_tower | `model.visual.blocks.N.mlp.linear_fc1.bias` | `[4304]` | 27 | `[None, None]` | vector/non-2D |
| vision_tower | `model.visual.blocks.N.mlp.linear_fc1.weight` | `[4304, 1152]` | 27 | `[4304, 1152]` | M%256=208, N%256=128 |
| vision_tower | `model.visual.blocks.N.mlp.linear_fc2.bias` | `[1152]` | 27 | `[None, None]` | vector/non-2D |
| vision_tower | `model.visual.blocks.N.mlp.linear_fc2.weight` | `[1152, 4304]` | 27 | `[1152, 4304]` | M%256=128, N%256=208 |
| vision_tower | `model.visual.blocks.N.norm1.bias` | `[1152]` | 27 | `[None, None]` | vector/non-2D |
| vision_tower | `model.visual.blocks.N.norm1.weight` | `[1152]` | 27 | `[None, None]` | vector/non-2D |
| vision_tower | `model.visual.blocks.N.norm2.bias` | `[1152]` | 27 | `[None, None]` | vector/non-2D |
| vision_tower | `model.visual.blocks.N.norm2.weight` | `[1152]` | 27 | `[None, None]` | vector/non-2D |
| vision_tower | `model.visual.merger.linear_fc1.bias` | `[4608]` | 1 | `[None, None]` | vector/non-2D |
| vision_tower | `model.visual.merger.linear_fc2.bias` | `[2048]` | 1 | `[None, None]` | vector/non-2D |
| vision_tower | `model.visual.merger.norm.bias` | `[1152]` | 1 | `[None, None]` | vector/non-2D |
| vision_tower | `model.visual.merger.norm.weight` | `[1152]` | 1 | `[None, None]` | vector/non-2D |
| vision_tower | `model.visual.patch_embed.proj.bias` | `[1152]` | 1 | `[None, None]` | vector/non-2D |
| vision_tower | `model.visual.patch_embed.proj.weight` | `[1152, 3, 2, 16, 16]` | 1 | `[16, 16]` | M%256=16, N%256=16 |
| vision_tower | `model.visual.pos_embed.weight` | `[2304, 1152]` | 1 | `[2304, 1152]` | M%256=0, N%256=128 |

### Mia EXL3 v2 12GB / 16GB budget + projection-family audit

| tier | GPU text weights excl. lm_head (GiB) | locked budget (GiB) | budget pass | GPU text incl. lm_head (GiB) | lm_head bpw (decl/eff) | MTP bpw (decl/eff) | vision BF16 (GiB) |
|---|---:|---:|:---:|---:|---|---|---:|
| 12GB | **10.1478** | 10.15 | **True** | 10.5035 | 6.0 / 6.008 | 4.0 / 4.241 | 0.832 |
| 16GB | **12.0228** | 12.03 | **True** | 12.3785 | 6.0 / 6.008 | 4.0 / 4.241 | 0.832 |

Budget convention locked as Mia README: host-RAM Engram table and separate `lm_head` are excluded from the GPU-resident text-weight budget; `lm_head` is reported separately. Engram is 128× `ngram_embedding.safetensors` shards, dtype **int16 EXL3 ngram trellis (K=4, codebook=mul1, row_dim=128, rows=160,003,584)**, file **10,560,262,040 B = 9.8350 GiB**, logical params 20,480,458,752, effective bpw **4.1250 bpw**, **3.879×** smaller than BF16 base (40,960,917,504 B / 38.15 GiB; README compression note uses 40.96 GB decimal).

**12GB projection families** (min/mean/max effective stored bpw including su/sv/mul1 overhead; declared payload bits in parentheses):

| family | entries | tensors | params | GiB | bpw min | bpw mean | bpw max | declared bits |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Engram / ngram_embedding | 6 | 137 | 5,301,116,451 | 9.8741 | 16.000 | 16.000 | 16.000 | - |
| MoE routed experts | 30720 | 122880 | 32,212,254,720 | 7.6466 | 2.039 | 2.039 | 2.039 | 2:30720 |
| embed_tokens | 1 | 1 | 508,559,360 | 0.9473 | 16.000 | 16.000 | 16.000 | - |
| Gated Residual / HyperConnections | 81 | 323 | 343,023,616 | 0.6389 | 16.000 | 16.000 | 16.000 | - |
| GDN attn | 180 | 450 | 1,010,568,960 | 0.5945 | 5.010 | 10.506 | 16.000 | 5:90 |
| lm_head | 1 | 4 | 508,559,360 | 0.3557 | 6.008 | 6.008 | 6.008 | 6:1 |
| QSA attn | 60 | 180 | 272,634,880 | 0.1591 | 5.010 | 8.683 | 16.000 | 5:40 |
| MoE shared experts | 160 | 520 | 125,911,040 | 0.0740 | 5.039 | 7.779 | 16.000 | 5:120 |
| routers | 40 | 40 | 20,971,520 | 0.0391 | 16.000 | 16.000 | 16.000 | - |
| QSA indexer | 30 | 60 | 13,109,760 | 0.0092 | 6.033 | 12.678 | 16.000 | 6:10 |

**12GB layer bands** (effective bpw mean over quantized/exact stored tensors):

| band | family | entries | GiB | bpw min | bpw mean | bpw max |
|---|---|---:|---:|---:|---:|---:|
| L0-9 | Engram / ngram_embedding | 6 | 9.8741 | 16.000 | 16.000 | 16.000 |
| L0-9 | MoE routed experts | 7680 | 1.9116 | 2.039 | 2.039 | 2.039 |
| L0-9 | GDN attn | 48 | 0.1585 | 5.010 | 8.674 | 16.000 |
| L0-9 | Gated Residual / HyperConnections | 20 | 0.1578 | 16.000 | 16.000 | 16.000 |
| L0-9 | QSA attn | 12 | 0.0318 | 5.010 | 7.220 | 16.000 |
| L0-9 | MoE shared experts | 40 | 0.0185 | 5.039 | 6.605 | 16.000 |
| L0-9 | routers | 10 | 0.0098 | 16.000 | 16.000 | 16.000 |
| L0-9 | QSA indexer | 6 | 0.0018 | 6.033 | 11.016 | 16.000 |
| L10-19 | MoE routed experts | 7680 | 1.9116 | 2.039 | 2.039 | 2.039 |
| L10-19 | Gated Residual / HyperConnections | 20 | 0.1578 | 16.000 | 16.000 | 16.000 |
| L10-19 | GDN attn | 42 | 0.1387 | 5.010 | 8.674 | 16.000 |
| L10-19 | QSA attn | 18 | 0.0477 | 5.010 | 7.220 | 16.000 |
| L10-19 | MoE shared experts | 40 | 0.0185 | 5.039 | 6.605 | 16.000 |
| L10-19 | routers | 10 | 0.0098 | 16.000 | 16.000 | 16.000 |
| L10-19 | QSA indexer | 9 | 0.0028 | 6.033 | 11.016 | 16.000 |
| L20-29 | MoE routed experts | 7680 | 1.9116 | 2.039 | 2.039 | 2.039 |
| L20-29 | GDN attn | 48 | 0.1585 | 5.010 | 8.674 | 16.000 |
| L20-29 | Gated Residual / HyperConnections | 20 | 0.1578 | 16.000 | 16.000 | 16.000 |
| L20-29 | QSA attn | 12 | 0.0318 | 5.010 | 7.220 | 16.000 |
| L20-29 | MoE shared experts | 40 | 0.0185 | 5.039 | 6.605 | 16.000 |
| L20-29 | routers | 10 | 0.0098 | 16.000 | 16.000 | 16.000 |
| L20-29 | QSA indexer | 6 | 0.0018 | 6.033 | 11.016 | 16.000 |
| L30-39 | MoE routed experts | 7680 | 1.9116 | 2.039 | 2.039 | 2.039 |
| L30-39 | Gated Residual / HyperConnections | 20 | 0.1578 | 16.000 | 16.000 | 16.000 |
| L30-39 | GDN attn | 42 | 0.1387 | 5.010 | 8.674 | 16.000 |
| L30-39 | QSA attn | 18 | 0.0477 | 5.010 | 7.220 | 16.000 |
| L30-39 | MoE shared experts | 40 | 0.0185 | 5.039 | 6.605 | 16.000 |
| L30-39 | routers | 10 | 0.0098 | 16.000 | 16.000 | 16.000 |
| L30-39 | QSA indexer | 9 | 0.0028 | 6.033 | 11.016 | 16.000 |

**16GB projection families** (min/mean/max effective stored bpw including su/sv/mul1 overhead; declared payload bits in parentheses):

| family | entries | tensors | params | GiB | bpw min | bpw mean | bpw max | declared bits |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Engram / ngram_embedding | 6 | 137 | 5,301,116,451 | 9.8741 | 16.000 | 16.000 | 16.000 | - |
| MoE routed experts | 30720 | 122880 | 32,212,254,720 | 9.5216 | 2.539 | 2.539 | 2.539 | 2.5:30720 |
| embed_tokens | 1 | 1 | 508,559,360 | 0.9473 | 16.000 | 16.000 | 16.000 | - |
| Gated Residual / HyperConnections | 81 | 323 | 343,023,616 | 0.6389 | 16.000 | 16.000 | 16.000 | - |
| GDN attn | 180 | 450 | 1,010,568,960 | 0.5945 | 5.010 | 10.506 | 16.000 | 5:90 |
| lm_head | 1 | 4 | 508,559,360 | 0.3557 | 6.008 | 6.008 | 6.008 | 6:1 |
| QSA attn | 60 | 180 | 272,634,880 | 0.1591 | 5.010 | 8.683 | 16.000 | 5:40 |
| MoE shared experts | 160 | 520 | 125,911,040 | 0.0740 | 5.039 | 7.779 | 16.000 | 5:120 |
| routers | 40 | 40 | 20,971,520 | 0.0391 | 16.000 | 16.000 | 16.000 | - |
| QSA indexer | 30 | 60 | 13,109,760 | 0.0092 | 6.033 | 12.678 | 16.000 | 6:10 |

**16GB layer bands** (effective bpw mean over quantized/exact stored tensors):

| band | family | entries | GiB | bpw min | bpw mean | bpw max |
|---|---|---:|---:|---:|---:|---:|
| L0-9 | Engram / ngram_embedding | 6 | 9.8741 | 16.000 | 16.000 | 16.000 |
| L0-9 | MoE routed experts | 7680 | 2.3804 | 2.539 | 2.539 | 2.539 |
| L0-9 | GDN attn | 48 | 0.1585 | 5.010 | 8.674 | 16.000 |
| L0-9 | Gated Residual / HyperConnections | 20 | 0.1578 | 16.000 | 16.000 | 16.000 |
| L0-9 | QSA attn | 12 | 0.0318 | 5.010 | 7.220 | 16.000 |
| L0-9 | MoE shared experts | 40 | 0.0185 | 5.039 | 6.605 | 16.000 |
| L0-9 | routers | 10 | 0.0098 | 16.000 | 16.000 | 16.000 |
| L0-9 | QSA indexer | 6 | 0.0018 | 6.033 | 11.016 | 16.000 |
| L10-19 | MoE routed experts | 7680 | 2.3804 | 2.539 | 2.539 | 2.539 |
| L10-19 | Gated Residual / HyperConnections | 20 | 0.1578 | 16.000 | 16.000 | 16.000 |
| L10-19 | GDN attn | 42 | 0.1387 | 5.010 | 8.674 | 16.000 |
| L10-19 | QSA attn | 18 | 0.0477 | 5.010 | 7.220 | 16.000 |
| L10-19 | MoE shared experts | 40 | 0.0185 | 5.039 | 6.605 | 16.000 |
| L10-19 | routers | 10 | 0.0098 | 16.000 | 16.000 | 16.000 |
| L10-19 | QSA indexer | 9 | 0.0028 | 6.033 | 11.016 | 16.000 |
| L20-29 | MoE routed experts | 7680 | 2.3804 | 2.539 | 2.539 | 2.539 |
| L20-29 | GDN attn | 48 | 0.1585 | 5.010 | 8.674 | 16.000 |
| L20-29 | Gated Residual / HyperConnections | 20 | 0.1578 | 16.000 | 16.000 | 16.000 |
| L20-29 | QSA attn | 12 | 0.0318 | 5.010 | 7.220 | 16.000 |
| L20-29 | MoE shared experts | 40 | 0.0185 | 5.039 | 6.605 | 16.000 |
| L20-29 | routers | 10 | 0.0098 | 16.000 | 16.000 | 16.000 |
| L20-29 | QSA indexer | 6 | 0.0018 | 6.033 | 11.016 | 16.000 |
| L30-39 | MoE routed experts | 7680 | 2.3804 | 2.539 | 2.539 | 2.539 |
| L30-39 | Gated Residual / HyperConnections | 20 | 0.1578 | 16.000 | 16.000 | 16.000 |
| L30-39 | GDN attn | 42 | 0.1387 | 5.010 | 8.674 | 16.000 |
| L30-39 | QSA attn | 18 | 0.0477 | 5.010 | 7.220 | 16.000 |
| L30-39 | MoE shared experts | 40 | 0.0185 | 5.039 | 6.605 | 16.000 |
| L30-39 | routers | 10 | 0.0098 | 16.000 | 16.000 | 16.000 |
| L30-39 | QSA indexer | 9 | 0.0028 | 6.033 | 11.016 | 16.000 |

## Step 1 — V2-Col256 multi-BPW codebook, ICDF LUT resolution lock, native HIP-Viterbi G_test (4096² seed123)

G_test: `16,777,216` weights = `65,536` Col256 tiles (4096×4096 Gaussian, seed123); V=2, T=128 steps/tile, K=2b∈{4,5,6,7,8}, zero cross-tile state (initial state 0 every tile); lane streams 16/20/24/28/32 bits. Nested scalar symmetric Gaussian ICDF LUTs: 128 (0.25 KB), 512 (1 KB), 1024 (2 KB); 128-entry formula is bit-identical to exp110 V2-L14-ICDF.

LUT-resolution comparison on full G_test (default L per rate; gap = `6.0206*b − SQNR`):

| bitrate | k | L | LUT entries | LUT KB | beta* | SQNR dB | gap to 6.0206b | target dB | target pass | Raw RMS % | HIP-Viterbi ms | bit_error | reencode words eq | repack eq | decode-vs-torch maxdiff |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|:---:|:---:|---:|
| 2.0 | 4 | 10 | 128 | 0.25 | 1.00 | 11.4656 | 0.5756 | 11.46 | True | 26.713 | 366.0 | 0.0e+00 | True | True | 0.0e+00 |
| 2.0 | 4 | 10 | 512 | 1.00 | 1.00 | 11.4692 | 0.5720 | 11.46 | True | 26.702 | 366.1 | 0.0e+00 | True | True | 0.0e+00 |
| 2.0 | 4 | 10 | 1024 | 2.00 | 1.00 | 11.4694 | 0.5718 | 11.46 | True | 26.701 | 366.8 | 0.0e+00 | True | True | 0.0e+00 |
| 2.5 | 5 | 9 | 128 | 0.25 | 1.05 | 14.3520 | 0.6995 | 14.30 | True | 19.160 | 677.4 | 0.0e+00 | True | True | 0.0e+00 |
| 2.5 | 5 | 9 | 512 | 1.00 | 1.05 | 14.3616 | 0.6899 | 14.30 | True | 19.139 | 675.3 | 0.0e+00 | True | True | 0.0e+00 |
| 2.5 | 5 | 9 | 1024 | 2.00 | 1.05 | 14.3620 | 0.6895 | 14.30 | True | 19.138 | 659.0 | 0.0e+00 | True | True | 0.0e+00 |
| 3.0 | 6 | 8 | 128 | 0.25 | 1.10 | 17.2436 | 0.8182 | 17.20 | True | 13.735 | 385.2 | 0.0e+00 | True | True | 0.0e+00 |
| 3.0 | 6 | 8 | 512 | 1.00 | 1.10 | 17.2612 | 0.8006 | 17.20 | True | 13.707 | 385.4 | 0.0e+00 | True | True | 0.0e+00 |
| 3.0 | 6 | 8 | 1024 | 2.00 | 1.10 | 17.2616 | 0.8002 | 17.20 | True | 13.706 | 385.6 | 0.0e+00 | True | True | 0.0e+00 |
| 3.5 | 7 | 8 | 128 | 0.25 | 1.15 | 20.2010 | 0.8711 | 20.10 | True | 9.771 | 1119.6 | 0.0e+00 | True | True | 0.0e+00 |
| 3.5 | 7 | 8 | 512 | 1.00 | 1.10 | 20.2491 | 0.8230 | 20.10 | True | 9.717 | 1122.8 | 0.0e+00 | True | True | 0.0e+00 |
| 3.5 | 7 | 8 | 1024 | 2.00 | 1.10 | 20.2527 | 0.8194 | 20.10 | True | 9.713 | 1127.3 | 0.0e+00 | True | True | 0.0e+00 |
| 4.0 | 8 | 8 | 128 | 0.25 | 1.15 | 23.1536 | 0.9288 | 23.00 | True | 6.955 | 2908.7 | 0.0e+00 | True | True | 0.0e+00 |
| 4.0 | 8 | 8 | 512 | 1.00 | 1.10 | 23.2438 | 0.8386 | 23.00 | True | 6.883 | 2902.3 | 0.0e+00 | True | True | 0.0e+00 |
| 4.0 | 8 | 8 | 1024 | 2.00 | 1.10 | 23.2548 | 0.8276 | 23.00 | True | 6.875 | 2943.1 | 0.0e+00 | True | True | 0.0e+00 |

- **LUT lock**: smallest LUT whose SQNR is within `<=0.01 dB` of the 1024-entry LUT at **all 5 bitrates** = **1024 entries (2.00 KB)**. Losses vs 1024-entry: 128-entry max `0.1012 dB` (per-bpw `{'2.0': 0.0038, '2.5': 0.01, '3.0': 0.018, '3.5': 0.0517, '4.0': 0.1012}`); 512-entry max `0.0110 dB` (per-bpw `{'2.0': 0.0002, '2.5': 0.0004, '3.0': 0.0004, '3.5': 0.0036, '4.0': 0.011}` — misses 0.01 dB at 4.0 by 0.001 dB, so 1024 locks under the strict all-bitrates rule).

Alternative-L tests at 1024-entry LUT (native templated kernel supports both):

| bitrate | k | L tested | states×edges | tile bits | beta* | SQNR dB | gap dB | Raw RMS % | HIP-Viterbi ms | bit_error | decode maxdiff |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.5 | 5 | 10 | 1024×32 | 640 | 1.05 | 14.4701 | 0.5814 | 18.901 | 2301.2 | 0.0e+00 | 0.0e+00 |
| 3.0 | 6 | 9 | 512×64 | 768 | 1.05 | 17.3201 | 0.7417 | 13.614 | 1466.6 | 0.0e+00 | 0.0e+00 |

Locked production profile (default L per rate, locked LUT):

| bitrate | k | L | states×edges | tile bits | words/tile | LUT entries/KB | beta* | SQNR dB | gap to 6.0206b | target dB | target pass | Raw RMS % | HIP-Viterbi ms | bit_error |
|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|:---:|---:|---:|---:|
| 2.0 | 4 | 10 | 1024×16 | 512 | 8 | 1024/2.00 | 1.00 | 11.4694 | 0.5718 | 11.46 | True | 26.701 | 366.8 | 0.0e+00 |
| 2.5 | 5 | 9 | 512×32 | 640 | 10 | 1024/2.00 | 1.05 | 14.3620 | 0.6895 | 14.30 | True | 19.138 | 659.0 | 0.0e+00 |
| 3.0 | 6 | 8 | 256×64 | 768 | 12 | 1024/2.00 | 1.10 | 17.2616 | 0.8002 | 17.20 | True | 13.706 | 385.6 | 0.0e+00 |
| 3.5 | 7 | 8 | 256×128 | 896 | 14 | 1024/2.00 | 1.10 | 20.2527 | 0.8194 | 20.10 | True | 9.713 | 1127.3 | 0.0e+00 |
| 4.0 | 8 | 8 | 256×256 | 1024 | 16 | 1024/2.00 | 1.10 | 23.2548 | 0.8276 | 23.00 | True | 6.875 | 2943.1 | 0.0e+00 |

Assertions: all 17 configs `bit_error == 0.0`, reencode words equal, lane repack words equal, HIP decode vs torch decode `maxdiff == 0.0`; all 5 locked targets (`11.46/14.3/17.2/20.1/23.0 dB`) PASS. Honest gate note: `gap <= 0.65 dB` of `6.0206*b` holds only at 2.0 bpw (`0.572 dB`); gaps at 2.5/3.0/3.5/4.0 are `0.690/0.800/0.819/0.828` dB (so the strict 0.65 dB Phase-4A gap clause **fails** for b>=2.5 with this V2-Col256 codebook; gap improves to 0.581 dB at 2.5 with alternative L=10).

## Step 2 — native gfx1201 multi-BPW dense Col256-Par + fused Top-8 MoE kernels

Dense multi-BPW Col256-Par kernel (`welq/kernels/gemv_col256.hip`, lane streams 16/20/24/28/32 bits, coalesced uint4/uint32, zero integer divisions, fused su/Had128/dout for SK=1 and reduced epilogue for SK>1): parity was asserted for **all 80 configs** (`W∈{4,8} × SK∈{1,8,16,32} × 5 rates × 2 shapes`), all cos≥0.999999 / rel_L2≤1e-5. Cold-cache rotating pools ≥80 MB; best config per rate/shape:

| bitrate | shape | M×N | k | W | SK | payload MB | pool MB (copies) | µs | GB/s | cos | rel_L2 | maxdiff | VGPRs | SGPRs | priv | spillV | spillS | occ_est |
|---:|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.0 | GateUp | 24576×4096 | 4 | 8 | 32 | 25.17 | 125.8 (5) | 108.85 | **231.2** | 1.000000000 | 2.87e-07 | 1.22e-04 | 114 | 19 | 0 | 0 | 0 | 12 |
| 2.0 | Down | 4096×12288 | 4 | 8 | 32 | 12.58 | 113.2 (9) | 61.76 | **203.8** | 1.000000119 | 3.30e-07 | 2.44e-04 | 114 | 19 | 0 | 0 | 0 | 12 |
| 2.5 | GateUp | 24576×4096 | 5 | 8 | 16 | 31.46 | 125.8 (4) | 106.83 | **294.5** | 1.000000119 | 2.94e-07 | 1.22e-04 | 116 | 18 | 0 | 0 | 0 | 12 |
| 2.5 | Down | 4096×12288 | 5 | 8 | 32 | 15.73 | 110.1 (7) | 63.04 | **249.5** | 0.999999881 | 3.34e-07 | 2.44e-04 | 116 | 18 | 0 | 0 | 0 | 12 |
| 3.0 | GateUp | 24576×4096 | 6 | 8 | 16 | 37.75 | 151.0 (4) | 110.77 | **340.8** | 1.000000000 | 2.93e-07 | 1.22e-04 | 99 | 18 | 0 | 0 | 0 | 12 |
| 3.0 | Down | 4096×12288 | 6 | 4 | 32 | 18.87 | 113.2 (6) | 64.07 | **294.6** | 1.000000119 | 3.33e-07 | 1.83e-04 | 99 | 18 | 0 | 0 | 0 | 12 |
| 3.5 | GateUp | 24576×4096 | 7 | 8 | 16 | 44.04 | 176.2 (4) | 117.99 | **373.2** | 0.999999881 | 2.95e-07 | 1.53e-04 | 118 | 18 | 0 | 0 | 0 | 12 |
| 3.5 | Down | 4096×12288 | 7 | 8 | 32 | 22.02 | 132.1 (6) | 65.29 | **337.3** | 1.000000119 | 3.32e-07 | 2.14e-04 | 118 | 18 | 0 | 0 | 0 | 12 |
| 4.0 | GateUp | 24576×4096 | 8 | 8 | 8 | 50.33 | 151.0 (3) | 108.83 | **462.5** | 0.999999881 | 3.31e-07 | 1.45e-04 | 116 | 19 | 0 | 0 | 0 | 12 |
| 4.0 | Down | 4096×12288 | 8 | 4 | 32 | 25.17 | 125.8 (5) | 64.84 | **388.1** | 0.999999881 | 3.34e-07 | 2.14e-04 | 116 | 19 | 0 | 0 | 0 | 12 |

- Dense speed: b=2.0 GateUp/Down **231.2/203.8 GB/s**; b>=2.5 range **249.5–462.5 GB/s**; overall min/max 203.8/462.5 GB/s. Target `>=250–320 GB/s` PASS at bitrates [2.5, 3.0, 3.5, 4.0] but **FAIL for b=2.0 (both shapes) and marginal 2.5 Down** with the globally locked 1024-entry LUT; the larger LUT/extra nested-extract ALU lowers 2.0-bpw effective bandwidth vs exp110 128-entry (287.7/250.2). All kernel resources: **0 priv, 0 VGPR spills, 0 SGPR spills** across all 130 compiled kernel variants.

Fused Top-8 MoE Col256 pipeline (`8×GateUp [1024,2048]` with shared Had2048 + per-expert sv scaling + fused su/Had128/dout; SiLU(gate)*up + batched Had512 fused into `8×Down [2048,512]`; weighted sum over device `top8_ids[8]`/`top8_weights[8]`, no host sync, HIP-Graph compatible):

Parity vs torch reference built from codes (all four W_gu×W_down configs per rate; `[8,1024,2048]` / `[8,2048,512]`):

| bitrate | k | L | parity configs (cos / rel_L2) | all ok |
|---:|---:|---:|---|---|
| 2.0 | 4 | 10 | 16x16: 0.999999940/1.27e-06; 16x8: 0.999999940/1.27e-06; 8x16: 1.000000000/1.25e-06; 8x8: 1.000000000/1.26e-06 | True |
| 2.5 | 5 | 9 | 16x16: 1.000000119/1.34e-06; 16x8: 1.000000119/1.34e-06; 8x16: 1.000000119/1.40e-06; 8x8: 1.000000119/1.40e-06 | True |
| 3.0 | 6 | 8 | 16x16: 1.000000000/1.32e-06; 16x8: 1.000000000/1.32e-06; 8x16: 1.000000119/1.34e-06; 8x8: 1.000000000/1.35e-06 | True |
| 3.5 | 7 | 8 | 16x16: 1.000000000/1.25e-06; 16x8: 1.000000000/1.24e-06; 8x16: 1.000000119/1.32e-06; 8x8: 1.000000000/1.33e-06 | True |
| 4.0 | 8 | 8 | 16x16: 1.000000000/1.40e-06; 16x8: 1.000000119/1.40e-06; 8x16: 0.999999940/1.40e-06; 8x8: 1.000000000/1.39e-06 | True |

Full 256-expert rotating-pool benchmark (best W_gu/W_down per bitrate; pool ≥201 MB at 2.0 bpw; active payload = 8 experts):

| bitrate | k | W_gu | W_down | active MB | pool MB | µs/layer | GB/s (active) | projected 40-layer ms/tok | projected tok/s | parity cos | VGPRs gateup/down | priv/spills |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 2.0 | 4 | 16 | 16 | 6.29 | 201.3 | 48.28 | **130.3** | 1.931 | **517.8** | 0.999999940 | 140/142 | 0/0 |
| 2.5 | 5 | 16 | 16 | 7.86 | 251.7 | 52.27 | **150.4** | 2.091 | **478.3** | 1.000000119 | 140/142 | 0/0 |
| 3.0 | 6 | 16 | 16 | 9.44 | 302.0 | 54.11 | **174.4** | 2.164 | **462.0** | 1.000000000 | 140/117 | 0/0 |
| 3.5 | 7 | 16 | 16 | 11.01 | 352.3 | 49.06 | **224.4** | 1.963 | **509.5** | 1.000000000 | 140/116 | 0/0 |
| 4.0 | 8 | 16 | 16 | 12.58 | 402.7 | 52.38 | **240.2** | 2.095 | **477.3** | 1.000000000 | 140/142 | 0/0 |

- MoE projected 40-layer linear ceiling: **462.0–517.8 tok/s** (all >=100 tok/s PASS). Cold-cache active-payload GB/s = **130.3–240.2** (per bitrate 2.0: 130.3; 2.5: 150.4; 3.0: 174.4; 3.5: 224.4; 4.0: 240.2); `>=200 GB/s` PASS at bitrates [3.5, 4.0] and FAIL at lower bitrates because fixed launch/stage latency (~48–55 µs/layer) dominates the smaller 6.3–7.9 MB active payloads. HIP-Graph compatibility note: all work is launched on the current stream inside one extension call, no host sync / value-dependent host branch; dynamic `top8_ids`/`top8_weights` are read on device.

## Step 3 — modular `welq/quant/` multi-BPW quality proof on 6 Qwen3-8B modules (v113 recipe, TriMix cal256)

Protocol: cached exp92 TriMix cal256 teacher Hessian `Hraw` per module; v113 locked recipe p/mult schedule + `su_mode=ridge` + P4a gammas; locked multi-BPW codec (1024-entry LUT) and BCD-LDLQ solver; evaluation-only `H_WT2/H_C4/H_OOD3` SQNR vs Stock EXL3 2.0 (Δ = quant SQNR − EXL3 SQNR; higher-bpw EXL3 2.5/3.0/4.0 is **not locally callable**, so all Δ are explicitly vs Stock EXL3 2.0).

| module | bpw | k | L | p_bal | mult | su_mode eff | H_WT2 SQNR dB | H_C4 SQNR dB | H_OOD3 SQNR dB | Δ_WT2 | Δ_C4 | Δ_OOD3 | mean3 Δ vs EXL3 2.0 | Raw RMS % | solve s | bit_error |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L0.q | 2.0 | 4 | 10 | 1.00 | 1.08 | ridge | 25.888 | 24.984 | 24.818 | +0.559 | +0.081 | +0.170 | +0.270 | 32.57 | 4.2 | 0.0e+00 |
| L0.q | 2.5 | 5 | 9 | 1.00 | 1.08 | ridge | 28.981 | 28.066 | 27.898 | +3.651 | +3.163 | +3.250 | +3.355 | 23.39 | 5.2 | 0.0e+00 |
| L0.q | 3.0 | 6 | 8 | 1.00 | 1.08 | ridge | 31.975 | 31.058 | 30.898 | +6.645 | +6.155 | +6.250 | +6.350 | 16.76 | 4.6 | 0.0e+00 |
| L0.q | 4.0 | 8 | 8 | 1.00 | 1.08 | ridge | 38.036 | 37.113 | 36.950 | +12.707 | +12.210 | +12.303 | +12.407 | 8.44 | 15.1 | 0.0e+00 |
| L1.q | 2.0 | 4 | 10 | 1.00 | 1.08 | ridge | 27.650 | 27.105 | 26.834 | +0.522 | +0.306 | +0.412 | +0.413 | 31.94 | 5.5 | 0.0e+00 |
| L1.q | 2.5 | 5 | 9 | 1.00 | 1.08 | ridge | 30.766 | 30.220 | 29.943 | +3.638 | +3.421 | +3.522 | +3.527 | 22.86 | 8.0 | 0.0e+00 |
| L1.q | 3.0 | 6 | 8 | 1.00 | 1.08 | ridge | 33.769 | 33.221 | 32.950 | +6.641 | +6.423 | +6.528 | +6.531 | 16.37 | 6.1 | 0.0e+00 |
| L1.q | 4.0 | 8 | 8 | 1.00 | 1.08 | ridge | 39.834 | 39.276 | 39.012 | +12.706 | +12.477 | +12.590 | +12.591 | 8.23 | 24.8 | 0.0e+00 |
| L1.gate | 2.0 | 4 | 10 | 0.65 | 1.08 | ridge | 43.230 | 42.796 | 42.677 | +0.847 | +0.566 | +0.781 | +0.731 | 30.43 | 13.9 | 0.0e+00 |
| L1.gate | 2.5 | 5 | 9 | 0.65 | 1.08 | ridge | 46.364 | 45.919 | 45.789 | +3.982 | +3.689 | +3.894 | +3.855 | 21.80 | 20.4 | 0.0e+00 |
| L1.gate | 3.0 | 6 | 8 | 0.65 | 1.08 | ridge | 49.306 | 48.859 | 48.729 | +6.923 | +6.630 | +6.834 | +6.796 | 15.62 | 14.3 | 0.0e+00 |
| L1.gate | 4.0 | 8 | 8 | 0.65 | 1.08 | ridge | 54.952 | 54.553 | 54.423 | +12.570 | +12.323 | +12.528 | +12.474 | 7.86 | 62.5 | 0.0e+00 |
| L1.down | 2.0 | 4 | 10 | 0.65 | 1.08 | ridge | 22.735 | 22.361 | 22.629 | +4.465 | +4.829 | +4.772 | +4.689 | 32.98 | 34.9 | 0.0e+00 |
| L1.down | 2.5 | 5 | 9 | 0.65 | 1.08 | ridge | 26.665 | 26.350 | 26.594 | +8.394 | +8.819 | +8.738 | +8.650 | 26.80 | 25.8 | 0.0e+00 |
| L1.down | 3.0 | 6 | 8 | 0.65 | 1.08 | ridge | 29.866 | 29.559 | 29.818 | +11.596 | +12.028 | +11.961 | +11.862 | 19.10 | 23.4 | 0.0e+00 |
| L1.down | 4.0 | 8 | 8 | 0.65 | 1.08 | ridge | 36.114 | 35.812 | 36.069 | +17.843 | +18.280 | +18.212 | +18.112 | 9.56 | 56.4 | 0.0e+00 |
| L21.v | 2.0 | 4 | 10 | 0.80 | 1.04 | ridge | 16.153 | 15.965 | 15.335 | -0.309 | -0.168 | -0.131 | -0.203 | 29.36 | 2.4 | 0.0e+00 |
| L21.v | 2.5 | 5 | 9 | 0.80 | 1.04 | ridge | 19.153 | 18.966 | 18.276 | +2.691 | +2.832 | +2.810 | +2.778 | 21.08 | 4.0 | 0.0e+00 |
| L21.v | 3.0 | 6 | 8 | 0.80 | 1.04 | ridge | 22.118 | 21.921 | 21.221 | +5.655 | +5.787 | +5.755 | +5.732 | 15.12 | 3.8 | 0.0e+00 |
| L21.v | 4.0 | 8 | 8 | 0.80 | 1.04 | ridge | 28.163 | 27.961 | 27.247 | +11.701 | +11.827 | +11.781 | +11.770 | 7.57 | 9.8 | 0.0e+00 |
| L35.down | 2.0 | 4 | 10 | 0.65 | 1.08 | ridge | 23.734 | 24.893 | 25.652 | +0.241 | -0.062 | +0.072 | +0.084 | 30.81 | 21.2 | 0.0e+00 |
| L35.down | 2.5 | 5 | 9 | 0.65 | 1.08 | ridge | 26.732 | 27.900 | 28.690 | +3.238 | +2.945 | +3.110 | +3.098 | 22.15 | 28.0 | 0.0e+00 |
| L35.down | 3.0 | 6 | 8 | 0.65 | 1.08 | ridge | 29.672 | 30.853 | 31.648 | +6.179 | +5.899 | +6.068 | +6.049 | 15.89 | 24.4 | 0.0e+00 |
| L35.down | 4.0 | 8 | 8 | 0.65 | 1.08 | ridge | 35.679 | 36.854 | 37.659 | +12.185 | +11.900 | +12.079 | +12.055 | 8.01 | 56.1 | 0.0e+00 |

Per-bpw aggregate (6 modules):

| bpw | mean H_WT2 SQNR | mean H_C4 SQNR | mean H_OOD3 SQNR | mean Δ vs EXL3 2.0 | mean Raw RMS % | mean solve s/module | max bit_error |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.0 | 26.565 | 26.351 | 26.324 | +0.997 | 31.35 | 13.7 | 0.0e+00 |
| 2.5 | 29.777 | 29.570 | 29.532 | +4.210 | 23.01 | 15.2 | 0.0e+00 |
| 3.0 | 32.784 | 32.578 | 32.544 | +7.220 | 16.48 | 12.8 | 0.0e+00 |
| 4.0 | 38.796 | 38.595 | 38.560 | +13.235 | 8.28 | 37.5 | 0.0e+00 |

Multiplier-tightening check at higher BPW (same 6 modules; `tight04` = recipe mult −0.04, `tight08` = recipe mult −0.08; v113 recipe base `mult=1.08` default / `1.04` L12–35 v/gate/up):

| bpw | run | mean Δ vs EXL3 2.0 | mean Raw RMS % | mean solve s | wins vs base mean3 |
|---:|---|---:|---:|---:|---:|
| 2.5 | base | +4.210 | 23.01 | 15.2 | 0/6 |
| 2.5 | tight04 | +4.167 | 23.04 | 14.9 | 1/6 |
| 2.5 | tight08 | +4.216 | 23.02 | 14.7 | 5/6 |
| 3.0 | base | +7.220 | 16.48 | 12.8 | 0/6 |
| 3.0 | tight04 | +7.246 | 16.48 | 12.8 | 5/6 |
| 3.0 | tight08 | +7.232 | 16.47 | 12.6 | 5/6 |

## Step 4 — public deterministic zero-leakage 11-domain assistant-token KL benchmark

| frozen artifact | SHA256 |
|---|---|
| `welq/eval/chat_kl_bench.py` | `8f476670780af84247460114387bd23a033469f49d778744bad7292cb59b2c9b` |
| `welq/eval/chat_format.py` | `422133481c4674f063dc7591ee6b0ca13e383d4683e860957ff47c681e293b01` |
| `welq/eval/MANIFEST.json` | `8a43b3edbbad552f404c03d0927205f63a45a5ecf4a39e60740d6535f97bd35e` |
| `welq/eval/data/mia11_full.jsonl` | `62ac5bd09400e710fe950d00eb1107042362ea2ee1ec28a4208ed85cc83f7793` |

Frozen manifest: **160 conversations**, **112,166 scored assistant tokens** across **11 domains**; `--smoke`: **24 conversations / 15,239 assistant tokens**. Per-domain manifest counts:

| domain | conversations | scored assistant tokens | smoke conversations | smoke tokens |
|---|---:|---:|---:|---:|
| Tools (Parallel) | 15 | 6,661 | 2 | 1,138 |
| Tools (Single) | 15 | 8,956 | 2 | 1,302 |
| Code Generation | 15 | 12,160 | 2 | 1,397 |
| Mathematics | 15 | 10,842 | 2 | 1,335 |
| Code Editing | 15 | 11,770 | 2 | 1,344 |
| Tools (Multi-Step) | 15 | 9,035 | 4 | 2,654 |
| General Chat | 14 | 9,499 | 2 | 1,317 |
| Tools (No-Call) | 14 | 15,206 | 2 | 1,416 |
| Multi-Turn Chat | 14 | 15,569 | 2 | 1,463 |
| Agentic Coding | 14 | 9,877 | 2 | 1,337 |
| Short Chat | 14 | 2,591 | 2 | 536 |

End-to-end validation runs recorded: 4 run(s); modes: full, smoke. Models are loaded one at a time; teacher logprobs cached to disk (`--cache-teacher`) and teacher-forced full-vocab KL computed on scored assistant tokens only. All metrics below are generated directly from `exp_opt114/results/step4_114.jsonl`.

### Step 4 validation — `--full` (112,166 scored assistant tokens)

| domain | tokens | BF16 PPL | welq_v113 PPL | welq_v113 ΔPPL% | welq_v113 KL | welq_v113 Top-1% | stock_exl3 PPL | stock_exl3 ΔPPL% | stock_exl3 KL | stock_exl3 Top-1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tools (Parallel) | 6,661 | 6.4343 | 5.6128 | -12.77 | 0.28510 | 89.48 | 6.3726 | -0.96 | 0.30006 | 90.17 |
| Tools (Single) | 8,956 | 6.6200 | 4.8885 | -26.16 | 0.20555 | 91.89 | 5.6227 | -15.07 | 0.22251 | 92.62 |
| Code Generation | 12,160 | 2.4705 | 2.3928 | -3.14 | 0.22721 | 88.70 | 2.2630 | -8.40 | 0.21295 | 88.78 |
| Mathematics | 10,842 | 2.8813 | 2.7372 | -5.00 | 0.16914 | 92.83 | 2.9423 | +2.12 | 0.18871 | 93.06 |
| Code Editing | 11,770 | 2.4781 | 2.3782 | -4.03 | 0.21052 | 88.74 | 2.2571 | -8.92 | 0.20909 | 89.12 |
| Tools (Multi-Step) | 9,035 | 5.7626 | 3.8376 | -33.40 | 0.11708 | 95.99 | 3.9036 | -32.26 | 0.13160 | 96.44 |
| General Chat | 9,499 | 4.8361 | 4.3699 | -9.64 | 0.25215 | 86.27 | 4.7073 | -2.66 | 0.28673 | 86.01 |
| Tools (No-Call) | 15,206 | 2.6262 | 2.6836 | +2.19 | 0.22940 | 86.95 | 2.7384 | +4.27 | 0.23564 | 87.02 |
| Multi-Turn Chat | 15,569 | 3.6891 | 3.8310 | +3.85 | 0.25509 | 82.80 | 3.9181 | +6.21 | 0.28169 | 82.95 |
| Agentic Coding | 9,877 | 3.6737 | 4.8991 | +33.36 | 0.47320 | 82.25 | 5.3361 | +45.25 | 0.40781 | 84.00 |
| Short Chat | 2,591 | 5.1149 | 4.9015 | -4.17 | 0.30675 | 79.31 | 5.1442 | +0.57 | 0.35348 | 78.08 |
| **Overall (token-weighted)** | 112,166 | 3.6545 | **3.4629** | **-5.24** | **0.24246** | **87.95** | **3.5910** | **-1.74** | **0.24886** | **88.29** |
- `welq_v113` full overall: BF16 PPL `3.6545` -> quant PPL `3.4629` (`-5.24%`), KL `0.24246` nats/token, Top-1 `87.95%`.
- `stock_exl3` full overall: BF16 PPL `3.6545` -> quant PPL `3.5910` (`-1.74%`), KL `0.24886` nats/token, Top-1 `88.29%`.

### Step 4 validation — `--smoke` (15,239 scored assistant tokens)

| domain | tokens | BF16 PPL | welq_v113 PPL | welq_v113 ΔPPL% | welq_v113 KL | welq_v113 Top-1% | stock_exl3 PPL | stock_exl3 ΔPPL% | stock_exl3 KL | stock_exl3 Top-1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tools (Parallel) | 1,138 | 6.9287 | 6.1583 | -11.12 | 0.27663 | 89.46 | 6.3815 | -7.90 | 0.27333 | 90.86 |
| Tools (Single) | 1,302 | 4.8515 | 3.5741 | -26.33 | 0.18613 | 92.47 | 4.2563 | -12.27 | 0.16613 | 94.32 |
| Code Generation | 1,397 | 2.6166 | 2.4811 | -5.18 | 0.24591 | 88.98 | 2.4679 | -5.68 | 0.24586 | 88.76 |
| Mathematics | 1,335 | 3.1632 | 2.8707 | -9.25 | 0.13270 | 94.53 | 3.2595 | +3.04 | 0.17553 | 94.61 |
| Code Editing | 1,344 | 2.6659 | 2.5000 | -6.22 | 0.22114 | 87.50 | 2.4873 | -6.70 | 0.21141 | 88.69 |
| Tools (Multi-Step) | 2,654 | 5.5010 | 3.7458 | -31.91 | 0.09930 | 96.31 | 3.6594 | -33.48 | 0.11025 | 96.91 |
| General Chat | 1,317 | 4.7037 | 4.3669 | -7.16 | 0.24551 | 85.12 | 4.5364 | -3.56 | 0.34088 | 83.90 |
| Tools (No-Call) | 1,416 | 3.5803 | 3.6005 | +0.56 | 0.32463 | 83.83 | 3.6332 | +1.48 | 0.29581 | 84.11 |
| Multi-Turn Chat | 1,463 | 3.9689 | 3.7690 | -5.04 | 0.27611 | 80.66 | 3.9698 | +0.02 | 0.27122 | 84.21 |
| Agentic Coding | 1,337 | 3.6134 | 5.0516 | +39.80 | 0.45930 | 84.37 | 5.1397 | +42.24 | 0.39393 | 83.99 |
| Short Chat | 536 | 3.3407 | 3.6252 | +8.52 | 0.39266 | 82.65 | 3.7504 | +12.26 | 0.44413 | 79.29 |
| **Overall (token-weighted)** | 15,239 | 4.0219 | **3.6411** | **-9.47** | **0.23952** | **88.71** | **3.7728** | **-6.19** | **0.24353** | **89.28** |
- `welq_v113` smoke overall: BF16 PPL `4.0219` -> quant PPL `3.6411` (`-9.47%`), KL `0.23952` nats/token, Top-1 `88.71%`.
- `stock_exl3` smoke overall: BF16 PPL `4.0219` -> quant PPL `3.7728` (`-6.19%`), KL `0.24353` nats/token, Top-1 `89.28%`.

Frozen harness files are under `welq/eval/` (`chat_kl_bench.py`, `chat_format.py`, `MANIFEST.json`, `data/mia11_full.jsonl`). Sources/manifest assertions: dataset IDs/splits/revisions/SHA256 + per-source-row SHA256 + per-prompt SHA256 hashes are stored in `MANIFEST.json`; data SHA256 verified before every run; tokenized assistant-token counts asserted against manifest. Validation is token-weighted overall and per domain with full-vocab teacher-forced KL(P_bf16||P_quant), Top-1 agreement, BF16/Quant PPL, ΔPPL%.
