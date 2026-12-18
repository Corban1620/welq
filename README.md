# Wavefront Entangled Lattice Quantisation (WELQ) for LLMs

Research code for **strictly-packed ~2.006 bpw weight quantization**, prototyped on
Qwen3-8B and extended to **Qwen4-35B-A3B (MoE + Engram)** on a single AMD RX 9070 XT
(gfx1201, 16 GB VRAM). Across 127 experiments:
**Phase 1 (exp1–96)** built the pure-PyTorch quantization harness and Sphere8/Col256
checkpoints (`v88`, `v89`, `v92`, locked `v95`); **Phase 2 (exp94–110)** moved to
native gfx1201 HIP kernels, codebook bake-offs, and the `Par-v5` warp-coalesced decode
kernel; **Phase 3 (exp111)** built the first full 252-matrix **WELQ-Trellis-Col256
`V2-L14-ICDF`** checkpoint and a live packed `B=1` HIP-Graph Qwen3-8B decode engine;
**Phase 3B (exp112)** tested a surgical propagated-`H_q` KLD patch (gate rejected —
clean-keep `v111` as `v112`) and upgraded the engine with native Split-KV FlashDecoding
GQA attention over a BF16 KV cache plus a lossless per-row symmetric INT8 `lm_head`;
**Phase 3C (exp113)** diagnosed the L12–35 v/gate/up KLD gap (v111 output-norm
shrinkage) and locked p=0.80/mult=1.04 + ridge-free `su_eff` scaling + lam=0.20 tiny
H_t blend, then built **v113** via full 36-layer sequential propagated-`H_q` replay —
closing ALL-GREEN quality gates (3-domain mean KLD 0.25069 < 0.25842, mean PPL 20.105
< 20.498, 5/6 wins vs Stock EXL3) while unchanged exp112 engines reproduce 108.2 tok/s
@ctx128 / 99.2 tok/s @ctx2048 in 4.37 GB VRAM. **Phase 4 (exp114–118)** added the
modular `welq/` production package, multi-BPW Col256 kernels/codebooks, the frozen
Mia-11 evaluator/harness, and Qwen4-35B-A3B streaming/Mia baselines, cal256 Hessians,
isolated L0–L3 + 4.125-bpw Engram pilot gates, the exp117 component-swap/cal512/L0-solver/v2
head-to-head, and the exp118 full 40-layer sequential WELQ v118 build with full 11-domain
Mia-11 head-to-head; **Phase 4F (exp119)** ran the Agentic Coding component-swap autopsy,
built zero-leakage `cal_long_qwen4`, tested a within-budget Delta-scale surgical v119
(honest quality-gate miss) and prototyped a packed v119 engine (honest parity/speed miss);
**Phase 4G (exp120)** completed the Step 0.1 Agentic Coding L20–L29 per-layer/band swap
attribution, expert-allocation and cal512-vs-cal_long coverage audit, and the mandatory
Step 0.2 1-layer cal_long V2-Col256 requant proof at L*=25 (R1/R2), which **failed its
strict both-clauses gate** (R1 Agentic 0.221612 PASS / smoke 0.084601 FAIL; R2 smoke
0.084151 PASS / Agentic 0.226596 FAIL), so Step 1 v120 rebuild and Step 2 eval were
honestly stopped; **Phase 4H (exp121)** selected `R1` (n_prior=2048, v118 rates) as the
`J_proxy = 0.91*smoke + 0.09*Agentic` L25 refinement winner, sequentially requantized all
10 routed layers L20–L29 on zero-leakage `cal_long_qwen4` with pure V2-Col256 and spent the
1,978,384 B v118 carry slack as +2 extra 2.5-bpw experts on the top-5 worst Agentic layers
(10 units = 1,966,080 B; final global slack 12,304 B), verified 40/40 `bit_error == 0.0`
with zero sidecars and all byte ceilings <= Mia 12GB, and scored the full 116,007-token
Mia-11 head-to-head: v121 Overall KL **0.084708** (4.03% lower than Mia, 1.84% lower than
v118) with 10/11 domain KL wins and Agentic KL 0.218399 (-0.010181 vs v118), but Top-1
93.119%, PPL 2.1541, the <=0.0847 KL target (missed by 0.000008) and >=93.2% Top-1 target
(missed by 0.081pp) are honest quality-gate misses (exp115–121; honest misses below);
**Phase 4I (exp122)** replaced the Qwen4 engine with a pure native `gfx1201` HIP decode
engine (42 bound launchers / 67 compiled device functions, **67/67 zero priv and zero
VGPR/SGPR spills**; 85/85 kernel unit tests `cos >= 0.99999988`) capturing embed, Engram
decode, all 40 layers and INT6 lm_head + argmax into one `hipGraphExec_t`, reaching
**102.73 tok/s wall @ctx128, 99.06 @ctx2048, 98.69 @ctx8192** (GPU event 103.33 / 99.65 /
99.25; Eager 98.15 / 94.31 / 93.93) vs Mia live 91.56 / 88.87 tok/s, peak **11.024 GiB
allocated / 11.051 GiB reserved**, 8.62 s load, graph-vs-eager logit `max|diff| = 0.0`
and dynamic `pos`/`kv_len` with zero re-capture. Exact-FP32-decoded v121 parity passes
(`cos 1.0000006/1.0000054`, `rel 2.0e-6/1.5e-6`, 64/64 + 64/64 greedy matches on both
real prompts; 192/192 incl. ID prompts), all kernel targets pass (MoE 51.87 us/layer, GDN
18.91 us/layer, QSA 0.298 ms@128 / 0.746 ms@2048, INT6 lm_head 0.638 ms / 598.5 GB/s,
Engram pre-step 17.27 us), but the literal BF16-decoded `qwen4_stream` reference is an
**honest parity miss** (`cos 0.9685/0.9762`, `rel 0.2547/0.2282`) because BF16 weight
rounding flips discrete top-8 router selections; protected v121/v118/v113/v95 assets are
unchanged. **Phase 5A (exp123)** audited Mia EXL3-v2/v3-16GB metadata (byte-identical text
allocation; calibration 384×2048 → 294×4096) and measured both 16GB baselines on full
Mia-11 (v2 KL 0.058186 / Top-1 94.466% / PPL 2.1519, live 91.129/88.410 tok/s; v3 KL
0.060386 / 94.278% / 2.1407, live 90.857/88.101 tok/s), locked the L25 expert policy
`A2_OptMix_20_25_30` (51/126/79 at 2.0/2.5/3.0 bpw) on the `J_proxy` tie-break, built the
full 40-layer `cal_long_qwen4` checkpoint **v123** (12,909,342,720 B GPU text excl.
lm_head = 12.022762 GiB <= Mia-16GB ceiling; 40/40 `bit_error == 0.0`; 0 sidecars; 0
priv/spills across 109 + 117 gemv + 67 decode compiled functions), and scored full
Mia-11: v123 KL **0.060077**, Top-1 **94.496%**, PPL 2.1549 — beats Mia v3-16GB KL/Top-1
and v121, beats both Mia-16GB builds on 7/11 domain KLs, but honestly trails Mia v2-16GB
in Overall KL and both Mia-16GB builds in PPL. Plugged directly into the exp122 native
engine it passes exact-FP32 v123 parity 64/64 + 64/64 (cos 1.0000013/1.0000074), graph-
vs-eager `max|diff| = 0.0`, and runs **101.75 / 97.80 / 97.37 tok/s @ctx128/2048/8192**
(peak 12.899 GiB) > Mia-16GB live 91.129/88.410. **Phase 5B (exp124)** upgraded the
multi-BPW codec/kernels (`TB_circ` circular tail-biting, `WAVA_free`, L=10/11/12,
fractional 1.5/2.25/2.75 rates): all 65 G_test configs plus 18 dense / 9 fused-MoE
configs passed strict bit-error 0 / repack / decode parity and 557 compiled functions
had 0 priv/spills. Raw-SQNR codec gains passed (+0.440/+0.407/+0.368 dB at 2.0/2.5/4.0)
but byte-accounted net-RD missed at 2.5 (−0.0006 dB) and 4.0 (−0.116 dB); MoE cold decode
passed <=60 µs/layer (max 56.94) while dense 2.0 LUT1024 bandwidth (186/164 GB/s) missed
the 280/250 target (LUT128 faster 239/220). A 66 B/row **WELQ-Engram-v2** (Had128+V2-
Trellis 4-bpw L5 TB fast, 22.951 dB, 340 s full encode, 5.50 µs `preadv`) fit the byte
ceiling exactly (10,560,236,544 B) and lowered v123 smoke/Agentic KL by 0.001905/0.006895,
triggering full Mia-11: **KL 0.059296 / Top-1 94.573% / PPL 2.1558** vs v123 0.060077 /
94.496% / 2.1549 and Mia v2-16GB 0.058186 / 94.466% / 2.1519 (beats v123 and Mia v3 in
KL, still trails Mia v2 in KL/PPL). The isolated L25 12GB/16GB dominance proof was an
**honest FAIL**: fine-mix and codec-only candidates were bit-exact and within Mia L25
bytes, and beat same-harness baseline hidden SQNR, but trailed Mia v2 L25 hidden SQNR at
both budgets; at 16GB they also trailed Mia `J_proxy`, FineMix max RMS exceeded 33.5%
(39.75/39.76%) and projected 40-layer time was 6.98–16.35 h (>3 h), so no 40-layer build
was run. Beating stock EXL3/QTIP at 2.0 bpw on paired WikiText-2 PPL/KLD was the first
milestone, not the final objective: later experiments explicitly test C4 and LAMBADA
generalization, downstream zero-shot accuracy, and wall-clock throughput rather than
overfitting to one benchmark or one model.

**Phase 5C (exp125)** rebuilt the deleted 66 B/row WELQ-Engram-v2 file deterministically (10,560,236,544 B) and ran its free full Mia-11 eval on read-only v121: KL 0.084883 / Top-1 93.145% / PPL 2.1547 (vs v121 0.084708/93.119%, Mia 12GB 0.088267; 4/11 and 10/11 domain KL wins). It then locked the fast TB_circ matrix-wrap kernel (K_WRAP=32; the requested 16-step version failed the 0.015 dB tolerance on 3/4 G_test configs, while wrap32 passes 4/4 with ΔSQNR within ±0.013 dB, 0 bit_error, 0 decode maxdiff, closure 0 bad, wall 1.13–1.20x Z0; T=64 Engram preserves full wrap), locked L25 recipe `F2_P2` (`F2_A2_Mix_TB`, gamma `P2B16`) with J_proxy 0.070998 vs v123 0.071344 and Mia v2 0.070673 at 185.53 s/layer and max RMS 28.87%, and built the 40-layer `welq_qwen4_35b_16gb_v125` checkpoint with WELQ-Engram-v2: GPU text excl./incl. lm_head 12,909,342,720 / 13,291,258,880 B (<= 12,909,355,024 / 13,291,275,284), Engram 10,560,236,544 B, 40/40 bit_error 0.0, zero sidecars, zero cal_long leakage. Full 116,007-token v125: KL 0.057042 / Top-1 94.576% / PPL 2.1468 vs Mia v2-16GB 0.058186/94.466% and Mia v3-16GB 0.060386/94.278% (7/11 and 8/11 domain KL wins; quality gate HONEST FAIL). Native engine parity 128/128 greedy matches (cos >= 1.000002), graph-vs-eager max|diff| 0.0, live wall 101.60/97.47/97.05 tok/s @ctx128/2048/8192, peak VRAM 12.899 GiB, 0 priv/spills; overall release verdict HONEST FAIL.

**Phase 6A (exp126)** completed the engine-only step (no checkpoint/quantization changes): Step 1 fused pure-native decode on v125/v121 (120.50/116.86/115.02 and 122.43/118.77/117.42 tok/s @ctx128/2048/8192, graph-vs-eager max abs diff 0.0, exact-FP32 128/128 greedy parity each, profile 1076→760 graph nodes, 133+298=431 compiled HIP functions all 0 priv/spills); Step 2 layer-major `prefill_chunked` with 67.2 MB scratchpad at 1,145–1,649 tok/s across 2K/8K × chunk128/256 × both ckpts (prefill-vs-decode cos >=1.0000015, rel <=0.000401, 32/32 greedy; peak VRAM <=13.567 GiB v125 / <=11.691 GiB v121); Step 3 `max_ctx=32768` + native per-(token,head) FP8 E4M3 KV cache (bf16-vs-fp8 ctx2048 prefill logits cos 1.0, first-step cos 0.999971, KV-cache cos 0.999661, 32/32 greedy; Mia-11 smoke KL 0.058719 bf16 → 0.058984 fp8, |ΔKL| 0.000265 <=0.001; v125 fp8 ctx16384/32768 live HIP-Graph 115.39/113.28 tok/s peak 13.963/14.735 GiB <=15.2) and clean `python -m welq.cli` smoke; full tables in `exp_opt126/README.md`.

**Phase 6B (exp127)** built the zero-leakage 4-bucket `cal_bal_qwen4` (800,000 tokens; Code/Diffs/Multi-step Agentic, Math/Formal, Tools JSON, Web/Multi-Turn Chat; 200,000 each; strict row/prompt/normalized-64-char-ngram disjointness vs all 160 MANIFEST conversations), locked the min-max fairness L25 recipe **B2_Fair_25dem** (F2_P2 allocation family, J_bal 0.064086 vs v125 L25 0.064520 and Mia v2 L25 0.063889, max RMS 28.75%, bit_error 0.0, exact 296,781,208 B), and built the 40-layer `welq_qwen4_35b_16gb_v127` checkpoint (TB_circ wrap32, P2B16, WELQ-Engram-v2, v121 INT6 lm_head; GPU text excl./incl. lm_head 12,909,342,720 / 13,291,258,880 B <= 12,909,355,024 / 13,291,275,284, Engram 10,560,236,544 B <= 10,560,240,920, 40/40 layers bit_error 0.0, 490 repack checks, zero sidecars/leakage, protected MD5/snapshots unchanged). Full 116,007-token Mia-11: v127 KL **0.047503** / Top-1 **94.962%** / PPL 2.1311 vs Mia v2-16GB 0.058186/94.466%/2.1519 and Mia v3-16GB 0.060386/94.278%/2.1407 (KL lower by 18.361% / 21.336%; ΔTop-1 +0.496 / +0.684 pp; domain KL wins 11/11 vs v2, 11/11 vs v3, 7/11 vs v125) -> quality release gate **PASS**. Unchanged exp126 engine: exact-FP32 parity **128/128**, graph-vs-eager max|diff| 0.0, heated graph 120.90/116.58/115.03 tok/s @ctx128/2048/8192 bf16 and 114.61 tok/s @ctx32768 fp8 (peak 14.043 GiB), chunk=256 prefill 1566.4 tok/s min at 2K/8K, 431 HIP functions 0 priv/spills -> engine gates **PASS**; overall release verdict **ALL-GREEN PASS**. Full tables/assertions in `exp_opt127/README.md`.

## Headline results (paired 20×1024 windows, 20,460 scored tokens vs BF16 teacher)

| checkpoint | WT2 test (PPL / KLD) | C4 validation (PPL / KLD) | LAMBADA OOD3 (PPL / KLD) |
|---|---:|---:|---:|
| BF16 teacher | 10.213 / 0.0000 | 15.400 / 0.0000 | 27.457 / 0.0000 |
| Stock EXL3 2.00 bpw | 12.100 / 0.3117 | 18.034 / 0.2254 | 31.361 / 0.2382 |
| welq_sphere_v88 (first packed win) | 11.727 / 0.2911 | — | — |
| **welq_sphere_v89 (WT2 champion)** | **11.448 / 0.2662** | 18.099 / 0.2518 | 31.593 / 0.2823 |
| **welq_sphere_v92 (balanced)** | 12.140 / 0.3121 | **17.362 / 0.2072** | **30.803** / 0.2485 |
| **welq_sphere_v95 (locked Phase 1)** | 11.803 / 0.2987 | 17.248 / 0.2044 | 30.865 / 0.2448 |
| **welq_col256_v111 (Phase 3 full 252)** | 11.857 / 0.3086 | 17.406 / 0.2212 | 31.312 / 0.2708 |
| **welq_col256_v112 (clean = v111)** | 11.857 / 0.3086 | 17.406 / 0.2212 | 31.312 / 0.2708 |
| **welq_col256_v113 (Phase 3C sequential H_q, ALL-GREEN)** | 11.888 / 0.2902 | 17.406 / 0.2086 | 31.021 / 0.2533 |

Qwen4-35B-A3B Phase 4 (Mia-11 --smoke, 15,766 Qwen4 official assistant tokens; full Mia-11 harness frozen):

| model / pilot | KL nats/tok | Top-1 % | ΔPPL % | stored bytes |
|---|---:|---:|---:|---:|
| Mia EXL3-v2-12GB full 40L (exp115 ref) | 0.091463 | 93.048 | -0.428 | 21,838,250,284 |
| exp115 WELQ L0-3 Match + INT4 Engram | 0.035130 | 95.928 | +0.013 | 11,495,560,600 |
| exp115 WELQ L0-3 OptMix (455 experts 2.5) + INT4 Engram | 0.032429 | 96.429 | -0.408 | 11,585,017,240 |
| exp116 isolated Mia Engram only / L0-3 only / L0-3+Engram | 0.017879 / 0.026579 / 0.027423 | 97.330 / 96.911 / 96.803 | +0.193 / +0.878 / +0.903 | 10,560,240,920 / 982,857,320 / 11,585,090,432 |
| exp116 WELQ Had128+NF4 Engram only | 0.017831 | 97.380 | +0.783 | 10,560,236,544 |
| exp116 WELQ SpineINT8 Unif20 (BF16 Engram) | 0.029789 | 96.575 | +0.051 | 982,220,672 decoder |
| exp116 WELQ SpineINT8 Mix1P (BF16 Engram) | 0.029127 | 96.562 | -0.009 | 982,613,888 decoder |
| exp116 WELQ SpineINT8 Mix1P + NF4 Engram | 0.030448 | 96.404 | +0.307 | 11,584,908,440 full |
| exp117 WELQ-L0_3-v2-Unif20 BF16 / +NF4 Engram | 0.026227 / 0.026840 | 96.822 / 96.714 | -0.060 / -0.015 | 982,521,728 decoder / 11,584,816,280 full |
| exp117 WELQ-L0_3-v2-OptMix BF16 / +NF4 Engram | 0.022775 / 0.024457 | 96.981 / 96.848 | +0.498 / +0.528 | 982,710,144 decoder / 11,585,004,696 full |

Qwen4-35B-A3B Phase 4E/4H full Mia-11 head-to-head (160 conversations, 116,007 Qwen4 official assistant tokens, 11 domains; exp118 v118 vs exp121 v121):

| model | Overall KL (nats/tok) | Top-1 % | ΔPPL % | PPL / notes |
|---|---:|---:|---:|---|
| BF16 teacher (exp118 layermajor cache) | 0.000000 | 100.000 | +0.000 | 2.1493 |
| Mia EXL3-v2-12GB (`q4_35b` ExLlamaV3, chunked target-row lm_head) | 0.088267 | 93.016 | -1.058 | 2.1266; 10.640 GiB peak |
| **WELQ-Qwen4-35B-A3B-12GB v118 (full 40 layers)** | **0.086271** | **93.180** | -0.424 | 2.1402; GPU text excl./incl. lm_head 10,894,110,720 / 11,276,026,880 B; Engram 10,560,236,544 B |
| **WELQ-Qwen4-35B-A3B-12GB v121 (exp121, cal_long L20–L29 requant)** | **0.084708** | 93.119 | +0.221 | 2.1541; GPU text excl./incl. lm_head 10,896,076,800 / 11,277,992,960 B; Engram 10,560,236,576 B; 10/11 domain KL wins vs Mia, Agentic KL 0.218399 (vs v118 0.228580); honest misses: KL >0.0847 by 0.000008, Top-1 <93.2% by 0.081pp, PPL worse |

Qwen4-35B-A3B Phase 4I native engine (exp122, packed v121, RX 9070 XT; 128 generated tokens after warmup, zero graph re-capture):

| ctx | Eager wall tok/s | Graph wall tok/s | Graph GPU tok/s | Mia live tok/s | Graph peak VRAM GiB |
|---:|---:|---:|---:|---:|---:|
| 128 | 98.15 | **102.73** | 103.33 | 91.56 | 11.024 |
| 2048 | 94.31 | **99.06** | 99.65 | 88.87 | 11.024 |
| 8192 | 93.93 | **98.69** | 99.25 | — | 11.024 |

Qwen4-35B-A3B Phase 5A full Mia-11 16GB showdown (exp123 v123; 160 conversations, 116,007 Qwen4 official assistant tokens, 11 domains):

| model | Overall KL (nats/tok) | Top-1 % | PPL | notes |
|---|---:|---:|---:|---|
| BF16 teacher (exp118 layermajor cache) | 0.000000 | 100.000 | 2.1493 | 116,007 tokens |
| Mia EXL3-v2-16GB | 0.058186 | 94.466 | 2.1519 | 12.515 GiB peak; live 91.129 / 88.410 tok/s @128/2048 |
| Mia EXL3-v3-16GB | 0.060386 | 94.278 | 2.1407 | 12.515 GiB peak; live 90.857 / 88.101 tok/s @128/2048 |
| WELQ-Qwen4-35B-12GB v121 | 0.084708 | 93.119 | 2.1541 | exp121; 12GB ceiling |
| **WELQ-Qwen4-35B-16GB v123 (exp123, full 40L cal_long)** | **0.060077** | **94.496** | 2.1549 | GPU text excl./incl. lm_head 12,909,342,720 / 13,291,258,880 B (<=12,909,355,024 / 13,291,275,284); 40/40 bit_error 0.0; 7/11 domain KL wins vs each Mia-16GB; honest misses: PPL vs Mia-16GB and KL vs Mia v2-16GB |

Qwen4-35B-A3B Phase 5A native engine (exp123 v123 plug-in into exp122 `qwen4_engine.py`; 128 generated tokens after warmup, zero graph re-capture):

| ctx | Graph wall tok/s | Graph GPU tok/s | Eager wall tok/s | Mia-16GB live best tok/s | Graph peak VRAM GiB |
|---:|---:|---:|---:|---:|---:|
| 128 | **101.75** | 102.49 | 97.31 | 91.13 | 12.899 |
| 2048 | **97.80** | 98.35 | 92.98 | 88.41 | 12.899 |
| 8192 | **97.37** | 97.90 | 92.69 | — | 12.899 |

Qwen4-35B-A3B Phase 5B pilot (exp124, no 40-layer build): Engram-v2 full Mia-11 + isolated L25 head-to-head

| model / L25 variant | budget | Overall KL / J_proxy | Top-1 % / hidden SQNR dB | notes |
|---|---:|---:|---:|---|
| **v123 + WELQ-Engram-v2 (Had128+V2-Trellis L5 TB fast)** | full 116,007 tok | **0.059296** | **94.573%** | 10,560,236,544 B (<=10,560,240,920); beats v123 0.060077 / 94.496% and Mia v3 0.060386 / 94.278%, trails Mia v2-16GB 0.058186 / 94.466% in KL |
| L25 baseline v121 / CodecOnly / FineMix / Mia v2 | 12 GB | 0.096830 / 0.094902 / 0.096348 / 0.098137 | SQNR 8.2016 / 8.2052 / 8.2088 / 8.2131 | FineMix & CodecOnly beat baseline+Mia J, trail Mia SQNR; FineMix max RMS 39.75% (>33.5), 6.98 h projected |
| L25 baseline v123 / CodecOnly / FineMix / Mia v2 | 16 GB | 0.071344 / 0.070761 / 0.070810 / 0.070673 | SQNR 9.4870 / 9.4898 / 9.4909 / 9.5048 | both beat baseline J but trail Mia J & SQNR; FineMix max RMS 39.76%, 16.35 h projected |

### Qwen4-35B-A3B Phase 5C full Mia-11 16GB showdown (exp125 v125; 160 conversations, 116,007 official assistant tokens, 11 domains)

| domain | v125 KL | v125 Top1 | Mia v2 KL | Mia v3 KL | KL vs v2 | KL vs v3 |
| --- | --- | --- | --- | --- | --- | --- |
| Tools (Parallel) | 0.083210 | 94.355% | 0.095612 | 0.101580 | W | W |
| Tools (Single) | 0.076097 | 94.183% | 0.078072 | 0.078953 | W | W |
| Code Generation | 0.027535 | 96.127% | 0.024801 | 0.024373 | L | L |
| Mathematics | 0.070008 | 95.607% | 0.063693 | 0.071353 | L | W |
| Code Editing | 0.031016 | 95.465% | 0.025159 | 0.025859 | L | L |
| Tools (Multi-Step) | 0.042205 | 97.224% | 0.042886 | 0.045876 | W | W |
| General Chat | 0.052896 | 93.691% | 0.069448 | 0.070008 | W | W |
| Tools (No-Call) | 0.034015 | 94.711% | 0.041630 | 0.040536 | W | W |
| Multi-Turn Chat | 0.039113 | 93.546% | 0.049364 | 0.053267 | W | W |
| Agentic Coding | 0.156155 | 91.451% | 0.129164 | 0.132655 | L | L |
| Short Chat | 0.052912 | 92.130% | 0.067915 | 0.069008 | W | W |
| **Overall** | 0.057042 | 94.576% | 0.058186 | 0.060386 | W | W |

### Qwen4-35B-A3B Phase 5C native engine (exp125 v125; single hipGraphExec_t, 128 generated tokens after warmup)

| ctx | Graph wall tok/s | Graph GPU tok/s | Eager wall tok/s | Peak VRAM GiB | Graph-vs-eager maxdiff | QSA ms | MoE ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 101.60 | 102.48 | 96.88 | 12.899 | 0.0 | 0.298 | 1.917 |
| 2048 | 97.47 | 98.24 | 92.67 | 12.899 | 0.0 | 0.752 | 1.923 |
| 8192 | 97.05 | 97.84 | 92.28 | 12.899 | 0.0 | 0.782 | 1.921 |

- `welq_col256_v111.pt` (V2-L14-ICDF Col256, 252/252 matrices): payload exact
  **2.000000 bpw** (1,736,441,856 B); linear payload + fp16 `(su_eff, sv)` + 256 B shared
  ICDF LUT = 1,741,897,984 B = **2.006284 bpw** (within nominal 2.00630 budget); file
  1,742,163,069 B. Strict reload-from-disk verification: 252/252 shape_ok, `bit_error == 0.0`,
  exact words re-pack equality, max |RMS_decoded − RMS_jsonl| 4.99e-05, **0/252 >33.5% RMS**
  (mean/max RMS 29.36% / 32.97% vs v95 31.16 / 33.42 and EXL3 29.81 / 33.49); solve_sum
  1927 s (cached TriMix cal256, zero LAMBADA).
- v111 vs Stock EXL3: **PPL wins 3/3, KLD wins 2/3 (5/6)**; 3-domain mean PPL 20.192 < 20.498
  but mean KLD 0.26686 > 0.25842 (LAMBADA KLD 0.2708 vs 0.2382) — quality gate fails the
  mean-KLD clause. v111 trails v95 on all three PPL/KLD domains.
- **4-task downstream (N=500)**: v111/v112 beat v95 on **all four** tasks — LAMBADA greedy
  **63.2%** vs 61.4% (+1.8pp, p=0.306; target-position KLD 0.3755 vs 0.3764; teacher top-1
  agreement 78% vs 75%), HellaSwag 57.6% vs 56.6%, ARC-Challenge 52.0% vs 48.8%,
  Winogrande 59.2% vs 58.0%. vs Stock EXL3: LAMBADA −5.0pp (p=0.0046), HellaSwag −0.4pp ns,
  ARC +1.6pp ns, Winogrande +1.2pp ns.
- **exp112 Part A (surgical `H_q` KLD patch attempt)**: swap audit (7 family + 4 band swaps,
  LAMBADA OOD3) flagged gate/up/v and L24-35 as the v95 gain; propagated `H_q` capture over
  cached TriMix cal256 (zero LAMBADA) produced 48 candidate patch matrices scored on
  WT2/C4/LAMBADA. No patch met the gate (best S3_combo48 mean KLD 0.26484 > 0.25842; S2
  0.26497; base 0.26686) → **clean keep v111 as `welq_col256_v112.pt`** (md5 identical
  `1d110ec6…`); `v111`/`v95`/EXL3 untouched. Strict reload + assembly `model_v112/`:
  252/252 `bit_error==0.0`, max RMS deviation 4.99e-5, 0/252 >35% RMS; fresh 3-domain and
  4-task evals are identical to v111. Quality gate remains FAIL on mean KLD (5/6 wins).
- **exp112 Part B (engine upgrade)**: BF16 KV cache + Split-KV FlashDecoding GQA attention
  (dynamic `kv_len` from device scalar; 512-thread pass1 with GQA-shared 4 Q heads and
  `uint4` BF16 staging, pass2 32-block shared-weight combine; 0 priv / 0 spills) gives
  36-layer attention **0.370 ms @ctx128 / 1.111 ms @ctx2048** (gates ≤0.45/≤1.25; exp111
  0.592/7.538) with cos ≥0.99999988 at ctx 128/2048/8192. Lossless per-row symmetric INT8
  `lm_head` (int8 + fp16 scale, ~622 MB) runs in **0.990 ms = 628.9 GB/s** (WT2
  |ΔPPL| 0.002945, |ΔKLD| 0.000295) replacing 1.986 ms BF16. Live engine on `model_v112`:
  **4.37 GB peak VRAM at ctx=2048** (≤5.0 gate; final ctx8192 peak 4.991 GB); end-to-end
  step-0 logits cos **0.999932 / 0.999948** (PASS ≥0.9999; max|diff| 0.313/0.241 now
  informational, larger than exp111 due to INT8 lm_head + BF16 KV), token match 32/32 + 2/32
  = 34/64 (prompt1 near-tie divergence unchanged); throughput (heated clocks, 128 steps):
  **ctx128 graph 9.199 ms = 108.7 tok/s** (eager 105.8; ≥105 PASS), **ctx2048 graph 10.061 ms
  = 99.4 tok/s** (eager 97.5; ≥90 PASS), **ctx8192 11.806 ms = 84.7 tok/s** (eager 83.1);
  components ctx128: linear 7.868, attn 0.370, norms 0.194, lm_head 1.008, embed 0.006 ms/tok.
- **exp111 live engine (historical baseline)**: loaded `welq_col256_v111.pt` directly
  (1.02 s, 6.80 GB peak VRAM); step-0 cos 0.999985/0.999991, max|diff| 0.097/0.084, token
  match 34/64; ctx128 graph 10.477 ms = 95.5 tok/s, ctx2048 17.284 ms = 57.9 tok/s
  (attention 0.592/7.538 ms). See `exp_opt111/README.md`.
- **exp113 Phase 3C (ALL-GREEN)**: Step0 forensic on L18.v/L18.up/L28.v/L28.gate found
  v111 output norm ratio 0.9822 vs v95 0.9844 / EXL3 0.9858 (systematic variance
  shrinkage); ablation locked p=0.80/mult=1.04 for L12–35 v/gate/up + exact ridge-free
  post-BCD `su_eff` scaling (`su_new = su_eff * diag(W_t H_rot Q^T)/diag(Q H_rot Q^T)`)
  + tiny `H_seq=0.80 H_q+0.20 H_t` blend (proved to beat pure H_q; Step0 probe mean3
  −0.0173 vs v111 −0.1118 dB, Δ_OOD3 −0.0316 vs −0.1006, RMS max 29.66%). Full
  36-layer sequential propagated-`H_q` replay over exact exp92 TriMix cal256 (zero
  LAMBADA) built `work/welq_col256_v113.pt`: 252/252 matrices, linear payload
  1,741,897,984 B = **2.006284262 bpw** (payload 1,736,441,856 B = 2.000000 bpw), file
  1,742,165,501 B = 2.006592 bpw; capture/forward 451.7 s + solve 1967.7 s = total wall
  2608.8 s (43.5 min; slower than 35 min estimate due extra damp/BCD passes). Strict
  reload + `model_v113/`: 252/252 shape_ok, `bit_error==0.0`, max RMS dev 4.93e-5,
  0/252 >35% RMS (0 >33.5%); mean/max RMS 29.56%/32.93% (0.3293 max) vs v111 29.36/
  32.97, v95 31.16/33.42, EXL3 29.81/33.49; direct kernel parity rel ≤3.92e-7.
  **3-domain quality PASS**: WT2 11.8879/0.29017, C4 17.4056/0.20861, LAMBADA
  31.0212/0.25329; 3-domain mean PPL **20.1049** < 20.4984, mean KLD **0.25069** <
  0.25842, wins vs EXL3 PPL 3/3 + KLD 2/3 = **5/6** (loses only LAMBADA KLD 0.2533 vs
  0.2382). WT2 INT8-lm_head sanity |ΔPPL| 0.000656, |ΔKLD| 0.000262 PASS. Downstream
  N=500: LAMBADA 63.0% (target KLD 0.3894, agree 76.8%), HellaSwag 57.0%, ARC 49.4%,
  Winogrande 62.6% → 4-task mean **58.00%** ≥ v95 56.2% PASS (ties v111 58.0%, below
  EXL3 58.65%). Unchanged exp112 live engine on v113: step-0 cos 0.9999308/0.9999714,
  max|diff| 0.2746/0.2064, greedy token match **64/64** across both prompts; ctx128 graph
  9.239 ms = **108.2 tok/s** (eager 105.6), ctx2048 10.077 ms = **99.2 tok/s** (eager
  97.3), ctx8192 11.806 ms = 84.7 tok/s (eager 83.2), VRAM **4.370 GB @ctx2048** (≤4.5
  PASS; final ctx8192 peak 4.991 GB), 32-token coherent sample (repetitive Paris answer).
  **ALL-GREEN PASS** (format/integrity, quality, downstream, speed/VRAM).
- All checkpoints are genuinely packed and reload-verified; dense BF16 imprint results
  from exp72/73 do **not** count and are documented as such.

## Method (current Phase 3C pipeline, exp110–113)

- **Codebook (`V2-L14-ICDF`)**: 1,024-state (10-bit overlap) V=2 trellis with `mul+xor`
  hash emit from a **128-level scalar fp16 ICDF LUT (0.25 KB, 256 B)**; 2 bits/weight
  payload on `[256 rows × 1 col]` independent Col256 tiles; 16 KB-LUT trellis variants
  (`V2-L16-2DLUT-KM` 11.457 dB, `V4-L16-KMeans4D` 11.349 dB) were explored in exp110 and
  kept as alternatives. G_test (4096², seed 123): V2-L14-ICDF 11.466 dB.
- **Rotation & scaling**: blk4096 Hadamard input rotation + blk128 output rotation,
  Sinkhorn row/col equilibration, per-row/col fp16 scales (`su_eff`, `sv`), `Dc=1`.
- **Solver**: block-LDLQ feedback-safe `iter0` with exact `Bld=1` Gauss-Seidel column
  LDLQ, then 4-pass `P4a` `[0.45, 0.20, 0.08, 0.03]` batched `B16` GH-BCD with
  per-256-row-tile summed-ΔJ acceptance and full-H pass revert guard, `mult=1.08`,
  post-BCD fp16 `su_eff` refit, `iter0_rms_cap=32.8%`, `rms_limit=max(33.5%, min(34.8%,
  iter0_rms+0.5%))`, exact 2.00630-bpw strict pack verification.
- **Calibration**: cached exp92 **TriMix cal256** fp32 Hessians (128 C4-train + 64
  FineWeb-Edu + 64 WT2-train tokens; **zero LAMBADA**), Hessian balancing `p=0.65`
  globally with an early-attention schedule (`p=1.0` on L0–5 q/k/v/o, `p=0.85` on
  L6–11 q/k/v/o, `p=0.65` elsewhere) confirmed in exp111 Step 0.
- **Decode kernel (`Par-v5` / `welqengine112.cu`)**: wave-coalesced `uint4` Col256 tiles;
  register-math trellis decode; 0.25 KB ICDF LUT in L1/global; fixed `ds_bpermute`
  (unconditional compute then select — the ternary form miscompiles on this HIP build);
  fused QKV (3-matrix per-tile `sv`) and GateUp (2-matrix) launches; `pre-WHT4` (4.5 µs)
  fused into `norm_prewht` for RMSNorm+WHT; residual add fused in epilogue; per-layer BF16
  KV caches. Best per-shape split-K: QKV SK16 W4 SF2, O SK16 W8 SF0, GateUp SK16 W4 SF0,
  Down SK32 W8 SF0 (spills 0, priv 0, VGPR 47–66).
- **exp112 attention + lm_head**: Split-KV FlashDecoding GQA over BF16 KV caches (dynamic
  `kv_len` from static device `pos_buf`, 4 Q heads per KV head, pass1 512 threads =
  4 Q heads × 4 token groups with `uint4` staging + online-softmax shared combine, pass2
  32 blocks shared weights + ILP4; Tmax=2304 default, `resize_cache` for ctx8192).
  Lossless per-row symmetric INT8 `lm_head` (int8 weights + fp16 scale, 256-thread
  coalesced `uint4` GEMV, 4 rows/block, fp32 logits buffer). All 23 compiled kernels:
  0 private / 0 spills.
- **exp112 surgical patch protocol**: propagate cached TriMix cal256 windows through
  `model_v111`, capture `H_q` output grams for candidate families, quantize with the locked
  `P4a B16 mult1.08 Bld1` recipe at `p_bal=0.75`, evaluate paired WT2/C4/LAMBADA; gate
  required mean KLD <0.25842 + mean PPL <20.498 + ≥5/6 wins; rejected patch triggers clean
  keep of v111 (byte-identical v112) with full reload/assembly verification.
- **exp113 Phase 3C sequential H_q replay + su_eff ridge refit**: standalone Qwen3
  `LayerRunner` forward over all 36 layers on exact exp92 TriMix cal256 (X_q on CPU bf16,
  bf16-WMMA→fp32 input grams at attn/o/mlp/down sites, freshly quantized linear weights
  fed forward layer-by-layer, per-layer crash-resumable layer files + atomic X_q state).
  Quantizer = locked V2-L14-ICDF Col256 P4a B16 Bld1 gammas 0.45/0.20/0.08/0.03 with
  post-BCD exact ridge-free row scaling `su_eff * diag(W_t H_rot Q^T)/diag(Q H_rot Q^T)`
  (H_rot no ridge, fp16 scale, fallback default if RMS>rlim), plus H_seq = (1−lam)H_q +
  lam H_t with lam=0.20 locked by Step0; p=1.0 L0–5 attn, 0.85 L6–11 attn, 0.80 L12–35
  v/gate/up, 0.65 otherwise; mult=1.04 L12–35 v/gate/up, 1.08 otherwise. Zero LAMBADA
  in calibration/Hessian/replay; same packed format runs unchanged exp112 engine.
- **Speed tooling (`fastcore/`, exp94)**: vectorized GPU encode/decode + bit-packer
  (bit-identical; pack 0.82 s, unpack 1.59 s, encode 0.62 s/down-proj), bf16-WMMA→fp32
  gram capture (rel_Frob ≤3e-4), memoized quantize cache, damp warm-start.

## Key lessons (hard-won)

- H_cal SQNR wins routinely fail to transfer to held-out PPL/KLD; end-to-end paired
  PPL/KLD and downstream accuracy are the only decision metrics.
- Calibration domain is a zero-sum dial (WT2 ↔ C4 ↔ LAMBADA); TriMix@0.65 balances it.
- Prev-lane shuffle intrinsics (`__shfl_up`, `ds_bpermute`) were broken in the odd/even
  ternary/predication forms on this HIP build; unconditional-then-select fixes `ds_bpermute`
  at zero cost. `v_int`/`v_dot2` single-fp16-x loses precision (rel ~2e-4); column-pair
  fdot2 hi/lo split passes (rel ~1e-5) but scalar fp32 remains fastest in Par-v5.
- 1-column Col256 torus tiles + trellis shaping close the 2 dB Gaussian gap vs Sphere8
  (G_test ~11.46 vs ~10.35 dB); on real spiky blocks, per-tile acceptance + full-H guard
  is essential (per-row BCD acceptance corrupts codeword validity, exp109).
- LAMBADA downstream accuracy is margin-erosion limited (lowest target-pos KLD yet worst
  greedy for v95); v111 improves greedy by +1.8pp over v95 but still trails Stock EXL3 by
  5.0pp while winning PPL 3/3 and KLD 2/3.

## Repository layout

All experiments live under `exp_opt/` (`exp_opt/exp_opt1/` … `exp_opt/exp_opt111/`,
plus `exp_opt2/fastcore/` shared infrastructure); single `main` branch.

- `exp_opt1/` — EXL3 harness lineage: pinned vendor checkout (`ba40190…`, not tracked),
  paired WT2 evaluation protocol (20×1024 windows vs cached BF16 teacher logits).
- `exp_opt2/` — CSLQ origins (mostly superseded) and `fastcore/` shared speed package.
- `exp_opt3/` … `exp_opt93/` — WELQ iteration history (Hadamard/LDLQ/BCD evolution,
  packability audit exp74, codebook bake-offs, first packed checkpoints v83/v88,
  WT2 champion v89, OOD audits and TriMix v92, Lambada residual forensics exp93).
- `exp_opt94/` … `exp_opt113/` — Phase 2–3C: EXL3 bpw audit & locked v95 (94–96),
  native gfx1201 GEMV kernels and alternative codebooks (97–106), WELQ-Trellis
  Col256, Par-v5 kernel / hip-graph rooflines, the Phase-3 full checkpoint + engine
  (107–111), the Phase-3B surgical patch audit + Split-KV/INT8-lm_head engine
  upgrade (112), and the Phase-3C KLD autopsy + full sequential H_q replay build of
  ALL-GREEN v113 (113).
- `exp_opt114/` … `exp_opt127/` — Phase 4–6B Qwen4-35B-A3B production package (`welq/`),
  multi-BPW Col256/HIP kernels, cal_long sequential builds v118/v121/v123/v125, the native
  Qwen4 decode engine, the exp124 Phase 5B codec/Engram/L25 pilot (no 40-layer build), the
  exp125 Phase 5C fast TB_circ L25 bake-off, 40-layer TB_circ v125 + WELQ-Engram-v2 build,
  full Mia-11 showdown, and parity/bench/audit, and the exp126 Phase 6A engine-only step
  (fused decode, chunked layer-major `prefill_chunked`, `max_ctx=32768` + FP8 E4M3 KV cache,
  and `welq.cli`), plus the exp127 Phase 6B v125 Code/Math routing audit, zero-leakage 4-bucket
  `cal_bal_qwen4`, min-max fairness L25 lock, 40-layer v127 build, full Mia-11 showdown and
  unchanged-engine validation (each README is generated from its `results/*.jsonl`).
- Per-experiment `results/*.jsonl` are the durable record; every README table is
  generated programmatically from them. Model weights, packed checkpoints (`*.pt`),
  gram caches and eval model copies (`work/`, `models/`) are gitignored — rebuild them
  with the per-experiment scripts (each README is the runbook).

## Evaluation protocol

- **PPL/KLD**: paired 20×1024-token windows (20,460 scored tokens) against cached BF16
  teacher logits on WikiText-2 test, C4 validation, LAMBADA test (strictly unseen OOD3);
  report PPL + KLD (nats/token) vs teacher; 3-domain means and win tally vs Stock EXL3.
- **Downstream (N=500)**: LAMBADA greedy first-token accuracy + target-position
  KL(teacher‖student) + teacher top-1 agreement; HellaSwag and ARC-Challenge `acc_norm`
  (mean per-token log-prob choice scoring); Winogrande accuracy; McNemar exact p.
- **Engine parity**: live packed engine vs HF `AutoModelForCausalLM` (fp32 reference on
  the same bf16 shards) step-0 logits cos ≥0.9999 (exp111 also required max|diff| ≤0.15;
  exp112 reports max|diff| as informational because INT8 lm_head + BF16 KV cache raise it
  to ~0.24–0.31) and greedy token match across 32 tokens on two prompts (reported /64).
- **Speed gates**: Phase 2 best-SK HIP-Graph ≤7.5 ms/tok linear roofline; Phase 3
  ≥90 tok/s live full-model `B=1` ctx=128; Phase 3B targets ≥105 tok/s @ctx=128,
  ≥90 tok/s @ctx=2048, VRAM ≤5.0 GB @ctx=2048, attention 36-layer component ≤0.45 ms
  @ctx128 / ≤1.25 ms @ctx2048, INT8 lm_head ≥500 GB/s & ≤1.25 ms (with WT2
  |ΔPPL| ≤0.01, |ΔKLD| ≤0.001).

## Phase 2 history (exp94–110, condensed)

- **exp94–96**: EXL3 bpw audit (uniform/family — no hidden budget); locked Phase-1
  `welq_sphere_v95.pt` (D_best, 252/252 packed @2.00630 bpw); zero-shot accuracy showed
  v95 trailing EXL3 on LAMBADA greedy despite PPL wins (margin erosion) and was
  best-known WELQ at the time (later v111 beats v95 on all 4 tasks).
- **exp97–102**: native gfx1201 Sphere8 decode kernels (parity PASS but speed-gated,
  load-only 340–448 GB/s); ABS_LUT/tree-v3/sparse-split; Prefix8 and Sym8 VQ codebooks
  trail Sphere8/v95 on real modules (iid/shaping mismatch; Sym8 loses at iter0 and
  BCD-gain ≈0).
- **exp103–106**: WELQ-Trellis (G_test 11.46–11.55 dB, first codebook to beat Sphere8
  shaping) + Col256 1-column LDLQ/BCD (avg mean3 vs EXL3 +0.734 dB, L1down ≈ v95) +
  native HIP Viterbi encoder; accounting locked (252 matrices, 72 gate/up, 1741.9 MB
  @2.00630 bpw, BF16 24.26 ms/tok).
- **exp107–108**: zero-hash/frac `1Mul2D` fallback to mul+xor; ALU Irwin-Hall 11.335 dB;
  `ds_bpermute` parity failure diagnosed; per-tile BCD acceptance required for strict
  re-pack; quality gates fail (+0.47/+0.61 dB avg).
- **exp109–110**: fixed `ds_bpermute`; V4-L15-KMeans4D 11.228 / V2-L14-2DLUTH-Strat
  11.316 / ICDF 11.466 / V2-L16-2DLUT-KM 11.457 dB; column-pair fdot2 hi/lo parity PASS;
  pre-WHT4 4.5 µs; GateUp/Down ≥250 GB/s; heated best-SK HIP-Graph 6.66–7.35 ms/tok
  (150.2–136.1 tok/s) → speed gate PASS. Full 6-module locked `P4a B16 mult1.08`:
  V2-L14-ICDF +0.860 dB (4/6, solve 16.6 s), V2-L16-2DLUT-KM +0.823 dB (4/6, 23.1 s) →
  both gates PASS, exp111 unlocked.

## Phase 3 — full checkpoint, live engine & sequential H_q (exp111–113)

- **exp111 checkpoint `welq_col256_v111.pt`**: 252/252 matrices @2.006284 bpw linear
  (payload exact 2.000000 bpw), strict reload 252/252 `bit_error == 0.0` + exact words
  re-pack, 0/252 >33.5% RMS, kernel parity cos 1.0 / rel 3.8e-7; solve_sum 1927 s.
- **exp111 quality**: 5/6 PPL/KLD wins vs Stock EXL3 (PPL 3/3, KLD 2/3), mean PPL 20.192 <
  20.498, mean KLD 0.26686 > 0.25842 (mean-KLD gate FAIL; LAMBADA KLD is the residual);
  beats v95 on all four downstream tasks (LAMBADA greedy 63.2% vs 61.4%).
- **exp111 engine** (`exp_opt111/README.md`): 6.80 GB peak VRAM; ctx=128 HIP-Graph
  10.477 ms/tok = 95.5 tok/s (eager 93.0; ≥90 PASS, ≥100 missed); ctx=2048 17.284 ms =
  57.9 tok/s (attention 7.538 ms); components ctx128: linear 7.773, attention 0.592,
  norms 0.187, BF16 lm_head 1.986, embed 0.005 ms/tok.
- **exp112 Phase 3B** (`exp_opt112/README.md`): A.1 swap audit + A.2 propagated-`H_q`
  surgical patches (48 matrices quantized, zero LAMBADA) — A.3 gate failed (best
  S3_combo48 mean PPL 20.286 / KLD 0.26484; S2 0.26497; base 0.26686; no patch ≥5/6
  with mean KLD <0.25842) → **clean keep v111 as `welq_col256_v112.pt`** (md5
  `1d110ec6…` equal; v95/EXL3 untouched); `model_v112/` strict reload 252/252
  `bit_error==0.0`, max RMS dev 4.99e-5, 0/252 >35% RMS; fresh 3-domain (WT2 11.857/
  0.30858, C4 17.406/0.22116, OOD3 31.312/0.27084) and 4-task downstream identical to
  v111. Engine upgrades: Split-KV FlashDecoding GQA over BF16 KV cache (dynamic
  `kv_len`, 512-thread pass1 GQA-shared + `uint4` staging, 32-block pass2 shared
  weights; 0 priv/0 spills) → attention 36-layer **0.370 ms @ctx128 / 1.111 ms
  @ctx2048 / 2.781 ms @ctx8192** (cos ≥0.99999988 vs PyTorch ref at 128/2048/8192,
  maxdiff ≤3.3e-7); lossless per-row symmetric INT8 lm_head **0.990 ms = 628.9 GB/s**
  (WT2 |ΔPPL| 0.002945, |ΔKLD| 0.000295, logit cos 1.0); engine **4.37 GB peak VRAM
  at ctx2048** (≤5.0 PASS; ctx8192 peak 4.991 GB), end-to-end step-0 cos 0.999932/
  0.999948 (≥0.9999 PASS; max|diff| 0.313/0.241 informational), token match 34/64;
  throughput **ctx128 9.199 ms = 108.7 tok/s** (eager 105.8), **ctx2048 10.061 ms =
  99.4 tok/s** (eager 97.5), **ctx8192 11.806 ms = 84.7 tok/s** (eager 83.1); components
  ctx128: linear 7.868, attention 0.370, norms 0.194, INT8 lm_head 1.008, embed 0.006.
- **exp113 Phase 3C** (`exp_opt113/README.md`): Step0 diagnosed v111 output-norm
  shrinkage on L12–35 v/gate/up (norm ratio 0.9822 vs EXL3 0.9858); locked p=0.80,
  mult=1.04, exact ridge-free `su_eff` ridge refit (alpha=0), lam=0.20 tiny H_t blend.
  Full 36-layer sequential H_q replay over exact TriMix cal256 (zero LAMBADA) built
  `welq_col256_v113.pt`: 252/252, linear 2.006284262 bpw, file 2.006592 bpw, total wall
  2608.8 s (capture 451.7 + solve 1967.7); strict reload/assembly max RMS dev 4.93e-5,
  0/252 >35% RMS (mean/max 29.56%/32.93%), kernel parity rel ≤3.92e-7. **ALL-GREEN**:
  WT2 11.888/0.2902, C4 17.406/0.2086, LAMBADA 31.021/0.2533 → mean PPL **20.1049**
  < 20.4984, mean KLD **0.25069** < 0.25842, wins vs EXL3 **5/6** (PPL 3/3, KLD 2/3);
  INT8 lm_head WT2 |ΔPPL| 0.000656 / |ΔKLD| 0.000262 PASS. Downstream N=500: LAMBADA
  63.0% (target KLD 0.3894, agree 76.8%), HellaSwag 57.0%, ARC 49.4%, Winogrande 62.6%
  → 4-task mean **58.00%** ≥ v95 56.2% PASS. Unchanged exp112 engine on v113: step-0
  cos 0.9999308/0.9999714, max|diff| 0.2746/0.2064, token match **64/64**; ctx128
  9.239 ms = **108.2 tok/s**, ctx2048 10.077 ms = **99.2 tok/s**, ctx8192 11.806 ms =
  84.7 tok/s, VRAM **4.370 GB @ctx2048** (≤4.5 PASS; ctx8192 peak 4.991 GB).
- **exp114 Phase 4A** (`exp_opt114/README.md`, new modular top-level `welq/`
  package): metadata-only Qwen4-35B-A3B + Mia EXL3 v2 12GB/16GB audit (1466 Qwen4
  tensors, 56.823B params, 105.84 GiB exact index match; Mia budgets 10.1478 GiB <=
  10.15 and 12.0228 GiB <= 12.03 PASS; Engram 9.835 GiB int16 / 4.125 bpw; no Qwen4
  weight shard downloaded). Multi-BPW V2-Col256 (`k=4..8`, zero cross-tile state) with
  one templated native HIP-Viterbi kernel: locked 1024-entry ICDF LUT (2 KB, strict
  all-bitrate <=0.01 dB rule), G_test SQNR 11.47/14.36/17.26/20.25/23.25 dB all minimum
  targets PASS, `bit_error==0`, decode-vs-torch `0.0`, words/repack equal; alt-L
  2.5 L10 14.470 dB, 3.0 L9 17.320 dB. Native multi-BPW dense Col256-Par + fused Top-8
  MoE kernels (0 priv / 0 spills across 130 audited functions, all parity
  cos>=0.999999 / rel<=1e-5): dense b>=2.5 249.5–462.5 GB/s (b=2.0 231.2/203.8 below
  250 target); MoE projected 40-layer 462–518 tok/s (>=100 PASS) but active-payload GB/s
  130.3/150.4/174.4/224.4/240.2 (only 3.5/4.0 >=200). Multi-BPW 6-module Qwen3-8B proof
  at 2.0/2.5/3.0/4.0 bpw: mean Δ vs Stock EXL3 2.0 **+1.00/+4.21/+7.22/+13.24 dB**,
  RMS 31.35/23.01/16.48/8.28%, 24/24 `bit_error==0`; mult-tightening sweep at
  2.5/3.0 shows no consistent gain, v113 schedule retained. Public deterministic
  zero-leakage Mia-11 harness frozen (160 conv / 112,166 assistant tokens; smoke 24 /
  15,239) and validated Qwen3-8B BF16 vs `welq_col256_v113.pt` vs Stock EXL3 2.0:
  full v113 **KL 0.24246 / Top-1 87.95% / ΔPPL -5.24%** vs EXL3 **0.24886 / 88.29% /
  -1.74%**. Honest strict Phase-4A misses: G_test gap <=0.65 dB only at 2.0 bpw
  (0.69–0.83 dB at 2.5–4.0), dense 2.0-bpw GB/s <250, MoE 2.0/2.5 GB/s <200; checkpoint
  md5s unchanged.
- **exp115 Phase 4B** (`exp_opt115/README.md`): streaming Qwen4 BF16 evaluator
  (7.204 GiB peak, 221.9 s smoke; full 112,166-token projection 1578.7 s >15 min
  threshold), frozen Mia-11 smoke baseline (15,766 Qwen4 tokens), zero-leakage
  `cal256_qwen4` (256x1024) Hessians, and L0-L3 WELQ-Col256 Match/OptMix pilots.
  Mia EXL3-v2-12GB full-model reference KL 0.091463 / Top-1 93.048% / ΔPPL -0.428%
  (q4_35b ExLlamaV3, 12.649 GiB). WELQ INT4 Engram 66 B/row = 4.125 bpw =
  10,560,236,544 B <= Mia stored payload 10,560,240,920 B. L0-L3 Match (dense 3.0 bpw,
  experts 2.0 bpw) KL 0.035130 / Top-1 95.928% / +0.013% ΔPPL at 11,495,560,600 B;
  OptMix (upgrade 455 experts to 2.5 bpw L=10) KL 0.032429 / Top-1 96.429% / -0.408%
  at 11,585,017,240 B <= Mia 11,585,090,432 B, but its second 2.5-bpw pass adds
  ~217–251 s/layer (projected ~261–283 min for 40 layers). Isolated Mia L0-L3 and
  Mia Engram controllers were not yet available in exp115.
- **exp116 Phase 4C** (`exp_opt116/README.md`, honest gate miss): extracted isolated
  Mia L0-L3 BF16 overrides + Mia Engram compact tables via ExLlamaV3 (no custom EXL3
  dequantizer) and isolated controls on Mia-11 smoke: Mia Engram-only KL 0.017879 /
  Top-1 97.330% / ΔPPL +0.193%; Mia L0-3-only 0.026579 / 96.911% / +0.878%;
  Mia L0-3+Engram 0.027423 / 96.803% / +0.903%; Mia live B=1 decode 91.56 tok/s
  @ctx128 and 88.87 tok/s @ctx2048. Engram bake-off (66 B/row): INT4-naive SQNR
  18.620 dB / KL 0.017806; **Had128+NF4 20.435 dB / KL 0.017831** (strictly beats Mia
  Engram KL and Top-1 97.380% vs 97.330%, full-encode projection 0.30 min, bit_error 0)
  — target KL <=0.008 missed; Sym4-4096 21.608 dB / KL 0.018518 (worse KL); V2-L4
  21.533 dB / projected 55.14 min rejected as ineligible and not smoke-scored.
  SpineINT8 pilot: per-row symmetric INT8 GDN/QSA/shared/router/indexer + WELQ-Col256
  4.0/2.0 bpw HC + exact norms = **161,185,664 B <= Mia spine 161,810,024 B**;
  Unif20 (all 1024 experts 2.0) and Mix1P (one 3.0-bpw L=8 expert, 1023 at 2.0;
  single pass) exact full bytes **11,584,515,224 / 11,584,908,440 B <= Mia 11,585,090,432 B**;
  Mix1P max layer 166.07 s (mean 162.41 s, projected 108.28 min <=2 h), all
  bit_error==0.0. **Quality gate FAILS**: Unif20 BF16-Engram KL 0.029789 / Top-1
  96.575%; Mix1P BF16-Engram 0.029127 / 96.562% (still worse than Mia L0-3-only
  0.026579 / 96.911%); Mix1P+NF4 Engram 0.030448 / 96.404% vs Mia L0-3+Engram
  0.027423 / 96.803%; layer SQNR close to Mia on cal batch but smoke KL does not
  transfer. Phase 4D/full 40-layer work not triggered. Protected `v113` md5
  `92dadb94…`, `v95` `d61571d4…`, `v111` `1d110ec6…` unchanged.
- **exp117 Phase 4D** (`exp_opt117/README.md`, honest partial gate miss): component-swap
  autopsy of exp116 WELQ-L0_3 vs isolated Mia on Mia-11 smoke: baseline WELQ Unif20 KL
  0.029789 / Top-1 96.575%; `swap_HC_routers` -> exact BF16 0.029372 (-0.000417),
  `swap_routed_gate_up` 0.028010 (-0.001779), `swap_routed_down` 0.027789 (-0.002000),
  `swap_all_routed` 0.026835 (-0.002954) vs isolated Mia 0.026579; `swap_GDN_QSA_shared`
  -> Mia worsens to 0.030468. Audit: WELQ expert weight RMS 29.03/27.09% vs Mia
  31.57/30.31% but smoke output norm ratios 0.9857/0.9686 vs Mia 0.9934/0.9828
  (shrinkage); cal256 smoke-weighted mass <2048 hits = 7.379% (uniform 21.289%);
  Engram mystery 0.017879 standalone vs +0.000844 on L0-3 (0 PLE keys; KL non-additive).
  Fix1 exact BF16 HC/routers/norms + calibrated spine: Spine-Col256-4bpw **144,766,848 B**
  (slack 17,043,176; H-SQNR 37.193 dB) vs Spine-Hybrid-Match **161,486,720 B** (slack
  323,304; 36.181 dB), both <= Mia spine 161,810,024 B; spine-only smoke L0-L3 SQNR
  33.97/33.47/31.97/30.25 vs 32.55/32.13/30.80/29.51 dB. Fix2 zero-leakage cal512_qwen4
  (512x1024=524,288 tokens, Qwen4 chat template, all manifest prompt/row/shingle/substring
  disjoint checks true), `H_seq=0.80 H_q + 0.20 H_t` capture 189.6 s; smoke-weighted
  cal512 hits <2048 = **1.206%** (from cal256 7.379%). Fix3 L0 256-expert solver sweep:
  lowest L0 KL p0.80/m1.04/n2048 + variance-preserving alpha=0.5 blend (`blend05`)
  **0.017772** (L0 SQNR 23.810 dB; beats `mia_l0_only` 0.017923) but p=0.80 spectral
  balancing exceeded the per-layer time budget; locked solver **p=1.0/m1.04/n2048/blend05**
  (L0 KL 0.017849, SQNR 23.738 dB, still beats Mia). V2-L15 blocked honestly: 2048-state
  L=11 exceeds the audited 1024-state/1024-thread HIP Viterbi kernel and is rejected by
  `CFGS[2.0] L_options=(10,)`. Step2 single-pass v2: Unif20 (Hybrid-Match spine)
  decoder/full **982,521,728 / 11,584,816,280 B**, max 177.3 s/layer (proj 112.8 min)
  PASS; OptMix (Col256 spine, 950/62/12 experts 2.0/2.5/3.0) **982,710,144 / 11,585,004,696 B**,
  max 199.4 s/layer (proj 129.2 min) FAIL because 4-bpw spine quantization costs
  36.8-44.1 s/layer. Smoke KL vs Mia: Unif20 BF16 0.026227 (+1.3%), NF4 0.026840
  (+2.1%); OptMix BF16 **0.022775 (+14.3%, target 15% missed by 0.000183)**, NF4
  0.024457 (+10.8%); Top-1 96.822/96.714/96.981/96.848% all miss >=97.0% (OptMix BF16
  misses by 0.019pp). All bit_error==0.0, byte budgets PASS, zero leakage and 0 priv /
  0 spills audit PASS; no 40-layer quantization was run; protected v113/v95 md5s unchanged.
- **exp118 Phase 4E** (`exp_opt118/README.md`, honest quality-gate miss): built the full
  40-layer sequential WELQ-Col256-OptMix Qwen4-35B-A3B checkpoint at strict Mia bytes.
  Engineering gates PASS: 40/40 layers `bit_error == 0.0`, 40/40 repack equality and
  expert coverage, GPU text excl./incl. lm_head **10,894,110,720 / 11,276,026,880 B**
  (<=10,896,089,104 / 11,278,009,364), Engram **10,560,236,544 B** (<=10,560,240,920),
  lm_head **381,916,160 B**, 226 HIP functions 0 priv/0 VGPR/0 SGPR spills, 26 dense +
  12 fused-MoE parity checks on reloaded L0/L2/L3/L39 all PASS, cal512 zero leakage,
  and cached-hidden BF16-vs-INT6 lm_head check 9.05 s <=30 s with ΔKL 0.000607.
  Expert bit-mix totals **2.0 9,289 / 2.5 832 / 3.0 119 of 10,240**; mean/max weight RMS
  26.90/29.80%; build wall 9511.6 s (158.5 min; 237.8 s/layer mean, 290.2 s max).
  Smoke (24 conv/15,766 tok): WELQ KL 0.084489 / Top-1 93.410%; full Mia-11 (160 conv /
  116,007 tok): WELQ KL **0.086271** vs Mia **0.088267** (strictly lower by 2.26%),
  Top-1 **93.180%** vs **93.016%** (+0.164 pp, PASS), domain KL wins **9/11** (PASS),
  but the 10–15% lower-KL target is missed (2.26% reduction) -> **honest quality-gate
  miss**. Step-0 INT6 lm_head Top-1 99.2135% also misses the 99.5% target. Protected
  `v113` md5 `92dadb94…` and `v95` md5 `d61571d4…` unchanged.

## Status

Research code, not a production release. Phase 1 checkpoints (`v89`, `v92`, `v95`) and
Phase-3 packed Col256 checkpoints `v111`/`v112`/`v113` are built and verified (252/252
strict reload + packed metadata; `v112` is a deliberate clean-keep byte-identical copy of
`v111`; `v113` is the Phase-3C sequential-`H_q` ALL-GREEN checkpoint at 2.006284 bpw
linear, md5 `92dadb94…`). **exp113 passes the full all-green gate**: Format & Integrity
PASS (252/252 `bit_error==0.0`, 0/252 >35% RMS, max RMS dev 4.93e-5, kernel parity,
engine logit cos ≥0.9999); Quality PASS (5/6 PPL/KLD wins vs Stock EXL3, 3-domain mean
PPL 20.1049 < 20.4984, mean KLD 0.25069 < 0.25842); Downstream PASS (4-task mean 58.00%
≥ v95 56.20%); Speed/VRAM PASS (108.2 tok/s @ctx128, 99.2 tok/s @ctx2048, 84.7 tok/s
@ctx8192, 4.370 GB peak VRAM @ctx2048 ≤4.5 GB; final ctx8192 peak 4.991 GB). Untouched
v111/v112/v95 md5s verified unchanged. Honest remaining gaps: (1) v113 WT2 PPL 11.888 is
slightly worse than v111 11.857 / v95 11.803 while WT2 KLD 0.2902 and C4 KLD 0.2086 are
much better; LAMBADA KLD 0.2533 still trails Stock EXL3 0.2382 (the single lost cell);
(2) downstream 4-task mean 58.00% ties v111 but trails EXL3 58.65% and teacher 61.45%;
LAMBADA greedy 63.0% still trails EXL3 68.2% by 5.2pp; (3) sequential build wall 2608.8 s
(43.5 min) exceeded the ~35 min estimate due extra damp/BCD passes; engine logit
max|diff| remains 0.27/0.21 from INT8 lm_head+BF16 KV (cos passes), and the 32-token
sample is coherent but repetitive; full 5,153-item Lambada split not run (N=500 protocol);
(4) linear core remains ~7.85 ms of ~9.24 ms and is emit/ALU bound at ~230 GB/s effective
on the 0.25 KB ICDF codebook.

**exp114 Phase 4A** is implemented, audited, and end-to-end validated on the frozen
Mia-11 harness (smoke + full), but its strict gate has three honestly reported misses:
G_test gap to 6.0206·b is 0.69–0.83 dB at 2.5–4.0 bpw (only 2.0 crosses <=0.65 dB),
dense 2.0-bpw bandwidth is 231/204 GB/s (<250), and MoE cold-cache bandwidth at
2.0/2.5 bpw is 130/150 GB/s (<200) although projected 40-layer throughput is 462–518
tok/s and all parity/bit-exact/spill/quality-target gates pass. See
`exp_opt114/README.md` and `exp_opt114/results/tables114.md`.

**exp115 Phase 4B** delivered the reusable Qwen4 streaming BF16 evaluator, frozen
Mia-11 smoke/full harness, Mia 12 GB baseline, zero-leakage cal256 Hessians, and
L0-L3 WELQ pilots; OptMix meets exact byte budgets but is a second-pass quantizer
(~261–283 min projected 40-layer), and isolated Mia L0-L3 controls were deferred.

**exp116 Phase 4C** completed true apples-to-apples isolated Mia controls, live Mia
decode throughput, the Had128+NF4 Engram upgrade (strict KL/Top-1 beat over isolated
Mia Engram, target <=0.008 KL missed), and a bytes/timing/bit-error-valid SpineINT8
single-pass L0-L3 pilot. Its quality gate honestly **FAILS**: Mix1P trails isolated
Mia on both BF16-Engram and NF4-Engram KL/Top-1; no 40-layer quantization or Phase 4D
work was started. All generated exp116 tables/verdict are reproducible from
`exp_opt116/results/*.jsonl` via `exp_opt116/scripts/make_tables116.py`; protected
checkpoint md5s are unchanged.

**exp117 Phase 4D** completed the forensic swap autopsy, exact-BF16 spine variants
with cal512 H_q/H_t calibration, L0 solver sweep, and both single-pass L0-L3 v2 pilots.
Byte budgets (982,521,728/982,710,144 decoder; 11,584,816,280/11,585,004,696 full),
bit_error==0.0, zero leakage vs MANIFEST, and 0 priv/spills audit all PASS. Honest gate
misses: quality target KL >=15% lower than Mia / Top-1 >=97.0% is narrowly missed by
OptMix BF16 (0.022775 = 14.3% lower, target missed by 0.000183; Top-1 96.981% vs 97.0%
missed by 0.019pp; NF4 10.8% lower / 96.848%), and OptMix single-pass time (max 199.4 s,
proj 129.2 min) exceeds <=180 s/layer / <=2 h due to Col256 4-bpw spine cost; Unif20
timing passes (max 177.3 s, proj 112.8 min). All generated exp117 tables/verdict are
reproducible from `exp_opt117/results/*.jsonl` via `exp_opt117/scripts/make_tables117.py`.

**exp118 Phase 4E** completed the first full 40-layer sequential WELQ-Col256-OptMix
Qwen4-35B-A3B checkpoint and the full 160-conversation / 116,007-token head-to-head
against Mia EXL3-v2-12GB. Byte budgets, 40/40 bit-exact integrity, zero leakage, native
kernel parity and spill audit all PASS; WELQ strictly wins Overall KL (0.086271 vs
0.088267, 2.26% lower), Top-1 (93.180% vs 93.016%) and 9/11 domains, but misses the
10–15% lower-KL target (honest quality-gate miss; Step-0 INT6 lm_head Top-1 also misses
99.5%). Full generated tables and method notes are in `exp_opt118/README.md`, reproducible
from `exp_opt118/results/*.jsonl` via `exp_opt118/scripts/make_tables118.py`; protected
checkpoint md5s are unchanged.

**exp119 Phase 4F** completed the Agentic Coding forensic autopsy (routed experts drive
79.2% of the v118→Mia KL gap, Engram 18.8%, spine 13.8%; cal512 count>=4096 covers only
82.8% of routes), built zero-leakage `cal_long_qwen4` (256 long 2052–4090 + 256 TriMix
1024 windows, 1,047,890 tokens), and assembled a byte-valid surgical v119 (40/40
bit_error 0, 10,894,346,526 B GPU text excl. lm_head including a 235,806 B weight-MSE
Delta-scale sidecar; protected md5s unchanged). Honest quality-gate FAIL: full Mia-11
v119 KL 0.089324 / Top-1 92.922% / PPL 2.1301 vs Mia 0.088267 / 93.016% / 2.1266 and
v118 0.086271 / 93.180% / 2.1402 — it lowers Agentic Coding KL by 1.90% vs v118 but
regresses 8 other domains (6/11 domain wins, -1.20% vs Mia). Part B prototyped
`welq/engine/qwen4_engine.py` loading packed v119 GPU-resident (10.70 GiB, 8.2 s load)
with packed Col256 dense/MoE kernels and a new audited INT6 lm_head/pre-WHT HIP
extension (228 functions, 0 priv/spills): it generates coherent text at 15.95 tok/s
@ctx128 (62.7 ms/tok, lm_head 0.965 ms/395 GB/s, 10.85 GiB peak) but is an eager hybrid,
lacks native HIP GDN/QSA/HIP-Graph, misses speed vs Mia 91.56/88.87 tok/s, and misses
parity (step-0 logit cos 0.988/0.998, 30/32 and 29/32 token matches). Full generated
tables/verdict: `exp_opt119/README.md` via `exp_opt119/scripts/make_tables119.py`.

**exp120 Phase 4G** (honest **STOP at mandatory Step 0.2 proof gate**; no v120 checkpoint)
completed Step 0.1 per-layer/band swaps on Agentic Coding (10,422 tokens): v118 base KL
0.226713 vs Mia 0.197408; L20–29 route-weighted 2.0-bpw share 91.1% (top-32 routed
91.6%; allocation 229–235/19–26/1–4 at 2.0/2.5/3.0), and cal512 >=4096 route-hit
coverage 80.7% vs **cal_long 86.8%** (weight hit 80.9% vs 86.9%; 2,047 vs 2,180 of
2,560 layer-experts). Step 0.2 real cal_long V2-Col256 requant proof at worst L*=25
(1,047,890 tokens, exact split-byte compressed hidden streams, 172 batches, bit_error
0.0, 209,717,248 expert / 246,449,560 layer bytes) failed the strict simultaneous gate:
R1 (n_prior=2048, same v118 rates) Agentic KL 0.221612 (-0.003919 vs same-eval v118
0.225530; PASS) but smoke KL 0.084601 (+0.000111 vs v118 0.084489, >0.0845; FAIL);
R2 (n_prior=4096, error-proxy reallocated same 28 upgrade units) smoke KL 0.084151
(-0.000339; PASS) but Agentic KL 0.226596 (+0.001065 vs same-eval v118; FAIL).
Per-expert RMS / H-weighted norm-ratio diagnostics (512 experts/candidate:
mean RMS 27.1–28.0% gate_up / 26.2% down; H-norm ratio 0.9819–0.9989) are recorded in
`exp_opt120/README.md` (generated by `exp_opt120/scripts/make_tables120.py` from
`exp_opt120/results/*.jsonl`); per the explicit STOP rule Step 1/Step 2 were not run.

**exp121 Phase 4H** (honest quality-gate **FAIL** despite KL wins) completed the L25
`J_proxy` refinement sweep, the full sequential L20–L29 V2-Col256 rebuild, strict 40/40
integrity, native kernel parity, and full 116,007-token Mia-11 evaluation. Step 0 tested
R1b (n_prior=1024, score allocation: smoke KL 0.084045, Agentic 0.226613, J_proxy 0.096876)
and R1c (n_prior=1024, v118 rates: smoke 0.085208, Agentic 0.226453, J_proxy 0.097921)
against R1 (n_prior=2048, v118 rates: smoke 0.084601, Agentic 0.221612, J_proxy 0.096932)
and v118 (J_proxy 0.097183): R1b had the lowest J_proxy but was ineligible because its
Agentic KL regressed +0.001082, so **R1 was locked** (eligible, Agentic -0.003919). Step 1
wrote `exp_opt121/work/welq_qwen4_35b_12gb_v121/` (40/40 layers; L0–19/L30–39 untouched
v118 copies/hardlinks; L20–29 real `quantize_welq_batch` V2-Col256 + P4aB16 full-H BCD
+ blend05, `bit_error == 0.0` on every tensor, zero sidecars; +2 extra 2.5-bpw experts on
L22/25/27/28/29 = 10 units = 1,966,080 B; L20–29 stored 2,460,171,000 B vs v118
2,458,204,920 B; GPU text excl./incl. lm_head 10,896,076,800 / 11,277,992,960 B <=
10,896,089,104 / 11,278,009,364 B; Engram 10,560,236,576 B <= 10,560,240,920 B; final
global slack 12,304 B; protected v113/v95 MD5s and 48-file v118 snapshot unchanged;
zero leakage vs MANIFEST). Reloaded L25/L29 native `gemv_col256.hip` dense+MoE parity
passed (cos >= 0.999999881, rel_L2 <= 6.42e-7); HIP audit 226 functions, 0 priv/spills.
Step 2 full 11-domain head-to-head (160 conv/116,007 tokens, cached BF16 teacher and Mia/
v118 refs): v121 Overall KL **0.084708**, Top-1 93.119%, PPL 2.1541 vs v118 0.086271 /
93.180% / 2.1402 and Mia 0.088267 / 93.016% / 2.1266; **10/11 domain KL wins vs Mia**
(only Agentic loses, though Agentic KL drops 0.228580 -> 0.218399 vs v118). Honest gate
misses: KL target <=0.0847 missed by 0.000008 (4.03% reduction vs Mia passes >=4%),
Top-1 target >=93.2% missed by 0.081 pp, and PPL regresses vs v118/Mia despite KL gain.
All generated tables/verdict are in `exp_opt121/README.md` via
`exp_opt121/scripts/make_tables121.py` from `exp_opt121/results/*.jsonl`; `qwen4_engine.py`
was not modified (dedicated exp122 engine follows).

**exp122 Phase 4I** (native engine only; no quantization, protected v121/v118/v113/v95
unchanged) replaced `welq/engine/qwen4_engine.py` with a pure native `gfx1201` HIP decode
engine (`welq/kernels/qwen4_decode.hip`): ZERO eager HF fallback in the B=1 loop (no
`Qwen4MoeDecoderLayer.forward`, no `StaticCache`, no Python per-expert loop), 42 bound
launchers / 67 compiled device functions with **0 priv / 0 VGPR spills / 0 SGPR spills**
across every compiled function (`-Rpass-analysis=kernel-resource-usage`), and 85/85
independent kernel unit tests (`min cos 0.999999881`, `max rel 8.645e-7`). One
`torch.cuda.CUDAGraph` (`hipGraphExec_t`) captures embed, Engram NF4 decode, all 40 layers,
INT6 lm_head + argmax; host pre-step computes 16 n-grams, `os.preadv`s 16×66 B rows into
pinned staging and enqueues H2D before ONE graph replay with device-side dynamic
`pos`/`kv_len` and zero re-capture (pre-step mean 17.27 us <=40 us). Kernel targets pass:
L25 mixed MoE 51.87 us/layer (<=65; 6×2.0/1×2.5/1×3.0), GDN L0 18.91 us/layer (<=35),
QSA 10-layer 0.298 ms@ctx128 (<=0.35) / 0.746 ms@ctx2048 (<=0.95) / 0.781@ctx8192, INT6
lm_head 0.638 ms / 598.5 GB/s (+argmax 0.648 ms <=0.75; >=520 GB/s). Live heated decode
(128 tokens after warmup): Graph wall **102.73 tok/s @ctx128** (GPU 103.33), **99.06
@ctx2048** (99.65), **98.69 @ctx8192** (99.25) vs Eager 98.15 / 94.31 / 93.93 and Mia
EXL3-v2-12GB live 91.56 / 88.87; peak GPU memory **11.024 GiB allocated / 11.051 GiB
reserved** (<=12.0 @ctx2048), load 8.62 s, graph-vs-eager logit `max|diff| = 0.0`.
Step 0 root cause of exp119 `cos=0.9879`: BF16 rounding of decoded WELQ weights in the
standard `qwen4_stream.py` BF16 reference flips discrete top-8 router selections (a hybrid
BF16-dense/float-expert test already flips L3 router p1 and yields ~0.043 rel-L2),
whereas the engine evaluates exact packed WELQ/INT8/INT6/NF4 values in float math. Against
the exact-FP32-decoded v121 reference parity passes (`cos 1.0000006 / 1.0000054`,
`rel_L2 2.0e-6 / 1.5e-6`, worst-pos cos >=0.9999988, 64/64 greedy on both real Qwen4Tokenizer
prompts, 32/32+32/32 on ID prompts, 192/192 total); against the literal BF16-decoded
`qwen4_stream` reference it is an **honest parity miss** (`cos 0.9685 / 0.9762`, `rel
0.2547 / 0.2282`, argmax 1/2) because BF16-decoded MoE weights (64 GB) cannot fit or be
used within 12 GiB. All generated tables/verdict are in `exp_opt122/README.md` via
`exp_opt122/scripts/make_tables122.py` from `exp_opt122/results/*.jsonl` (hard assertions
on cell parity, logit/greedy parity, zero spills/priv, speed/VRAM gates and protected MD5s).

**exp123 Phase 5A** (Mia EXL3-16GB audit + full 40-layer cal_long WELQ-Qwen4-35B-16GB
v123 + full Mia-11 showdown + exp122 engine plug-in) completed all stages. Step 0 metadata
audit: v2-16GB and v3-16GB text allocations are byte/shape/bits identical (31,275 text
keys, 40 layers 11,883,831,312 B, 2.61 bits; GDN/QSA/shared 5 bpw, QSA indexer INT8,
routed experts all declared 2.5 bpw, Head 6 bits, MTP 4 bits, Engram 10,560,240,920 B
stored/10,560,262,040 B file; v3 adds 1,137 keys: 128 duplicate ngram shards, 788 MTP,
221 vision; calibration changes 384×2048 → 294×4096). Both baselines scored on full
Mia-11: v2 KL 0.058186/Top-1 94.466%/PPL 2.1519 and v3 KL 0.060386/94.278%/2.1407; live
B=1 heated decode v2 91.129/88.410 tok/s @ctx128/2048 (peak 12.0/12.034 GiB), v3
90.857/88.101 (12.0/12.034 GiB). L25 pre-flight (`cal_long_qwen4`, 1,047,890 valid
tokens, 172 batches) compared A1_Unif25_plus_30 (0/228/28, 296,781,208 B, hidden SQNR
8.1536 dB, Agentic KL 0.221481, smoke 0.084136) vs A2_OptMix_20_25_30 (51/126/79, same
bytes, SQNR 8.1556 dB, Agentic 0.222152, smoke 0.082858): no strict dominance on both
KLs, so A2 was locked by the exp121-convention `J_proxy = 0.91*smoke + 0.09*agentic`
(0.095394 vs 0.096497; A2 also faster 182.6 vs 218.0 s). Step 1 built all 40 layers
sequentially from `cal_long_qwen4` (`P2B16` spine gammas 0.35/0.06, V2-Col256
P4aB16/blend05 n_prior=2048, H_seq=0.8H_q+0.2H_t, 51/126/79 experts per layer except
QSA 51/131/74; global 2040/5080/3120; wall 15,066.7 s). Strict reload integrity: 40/40
layers `bit_error == 0.0`, 490 repack-equality checks, 1,129 tensors, zero sidecars,
layer stored 11,883,819,008 B vs budget sum 11,883,831,312 B (final slack 12,304 B);
GPU text excl. lm_head 12,909,342,720 B / 12.022762 GiB <= 12,909,355,024 B, incl.
lm_head 13,291,258,880 B / 12.378449 GiB <= 13,291,275,284 B; Engram 10,560,236,544 B
+ 32 B LUT <= 10,560,240,920 B; lm_head 381,916,160 B <= 381,920,260 B; zero leakage
vs MANIFEST (1,047,890 tokens, 512 windows); protected v113 md5 `92dadb94…`, v95 md5
`d61571d4…`, 48-file v118 and v121 snapshots unchanged. Native `gemv_col256.hip`
parity on reloaded L0/L25/L39 passes 19/19 dense + 9/9 fused MoE groups (`cos >=
0.99999988`, `rel_L2 <= 6.23e-7`); resource audits 0 priv/0 VGPR/0 SGPR spills across
109 (logn7) + 117 (logn10) + 67 (qwen4_decode) compiled functions. Step 2 full Mia-11:
v123 Overall KL **0.060077**, Top-1 **94.496%**, PPL 2.1549 (+0.260% vs BF16); vs Mia
v3-16GB KL -0.000309 / Top-1 +0.218 pp / PPL worse, vs Mia v2-16GB KL +0.001891 /
Top-1 +0.030 pp / PPL worse, vs v121 KL -0.024631 / Top-1 +1.378 pp / 11/11 domains
(7/11 domain KL wins vs each Mia-16GB build). Plugged directly into the unchanged
exp122 `welq/engine/qwen4_engine.py`, exact-FP32-decoded v123 parity passes 64/64 +
64/64 greedy (step-0 cos 1.000001311 / 1.000007391, rel 2.60e-6 / 1.63e-6, worst-pos
cos >= 0.99999934), graph-vs-eager logit `max|diff| = 0.0` (argmax match), one
captured graph, dynamic pos/kv OK, peak 12.899 GiB alloc / 12.926 GiB reserved (<=14.0),
and heated single-capture HIP-Graph wall decode **101.75 / 97.80 / 97.37 tok/s
@ctx128/2048/8192** (GPU 102.49 / 98.35 / 97.90; eager 97.31 / 92.98 / 92.69), strictly
beating Mia-16GB live 91.129 / 88.410 tok/s. All generated tables/verdict are in
`exp_opt123/README.md` via `exp_opt123/scripts/make_tables123.py` from
`exp_opt123/results/*.jsonl` (exact cell parity, byte ceilings, bit_error 0.0, zero
leakage, 0 spills/priv, protected MD5/snapshots unchanged); `v123` checkpoint lives in
ignored `exp_opt123/work/welq_qwen4_35b_16gb_v123/` and was not committed.

**exp124 Phase 5B** (quality codec leap pilot; no 40-layer build) upgraded the codec and
kernel stack additively: `welq/kernels/viterbi_col256.hip` added fused forward/backward
circular tail-biting (`TB_circ`, zero overhead), `WAVA_free`, multi-state `L=10/11/12`
(with `SPT`/compact traceback), fractional alternating-k rates 1.5/2.25/2.75 and T=64
Engram configs; `welq/kernels/gemv_col256.hip` added the matching TB/fractional dense and
fused Top-8 MoE kernels with unconditional `ds_bpermute` wrap. Full G_test (4096² seed 123,
65 configs) and all candidate layers pass `bit_error == 0.0`, repack equality and
HIP-vs-torch decode `maxdiff == 0.0`; 18 dense + 9 fused-MoE configurations pass native
parity (`cos >= 0.999999`, `rel_L2 <= 1e-5`), and `-Rpass-analysis=kernel-resource-usage`
over 51 viterbi + 257 gemv-l10 + 249 gemv-l7 compiled functions reports **0 priv / 0 VGPR
spills / 0 SGPR spills**. Raw-SQNR codec improvements are +0.4397/+0.4066/+0.3684 dB at
2.0/2.5/4.0 bpw (WAVA_free L12/L10/L9), passing the raw thresholds, but byte-accounted net
RD (`ΔSQNR − 6.0206·Δbpw`) is +0.2447/+0.2494/+0.2341 dB and honestly **misses 2.5 (0.0006
dB) and 4.0 (0.116 dB)**; `TB_circ` itself reaches +0.2447 (L12 @2.0), +0.2494 (L10 @2.5)
and +0.2341 (L9 @4.0) net. MoE fused cold decode passes <=60 µs/layer (max 56.94); dense
2.0 LUT1024 cold bandwidth is 186.3/163.8 GB/s (GateUp/Down), below the 280/250 target and
slower than LUT128 238.9/219.8 GB/s (honest diagnostic miss). Step 2 built the exact
66 B/row **WELQ-Engram-v2 = Had128 + V2-Trellis 4-bpw L5 TB fast-scale**: cal SQNR 22.9507
dB, CPU `preadv` decode 5.50 µs/row, full 160,003,584-row encode 340.0 s (GPU 296.5 s),
file 10,560,236,544 B <= 10,560,240,920, reload byte error 0.0, zero sidecars. Plugged
directly onto read-only v123 it lowered smoke KL 0.060535 -> 0.058630 (−0.001905) and
Agentic KL 0.180635 -> 0.173740 (−0.006895), so the full 116,007-token Mia-11 eval was
run: **v123+Engram-v2 KL 0.059296 / Top-1 94.573% / PPL 2.1558** vs v123 0.060077 /
94.496% / 2.1549, Mia v3-16GB 0.060386 / 94.278% / 2.1407 and Mia v2-16GB 0.058186 /
94.466% / 2.1519 (beats v123 and Mia v3 in KL, still trails Mia v2 in KL/PPL). Step 3
isolated L25 12GB/16GB ablation on regenerated cal_long streams gave bit-exact candidates
within Mia L25 budgets: paired same-harness `J_proxy` 12GB baseline 0.096830 / CodecOnly
0.094902 / FineMix 0.096348 / Mia 0.098137 and 16GB 0.071344 / 0.070761 / 0.070810 /
0.070673; hidden SQNR 8.2016 / 8.2052 / 8.2088 / 8.2131 dB (12GB) and 9.4870 / 9.4898 /
9.4909 / 9.5048 dB (16GB). FineMix beat baseline J both budgets but trailed Mia hidden
SQNR both budgets and Mia J at 16GB, had max RMS 39.75/39.76% (>33.5%), and projected
40-layer quant time 6.98/16.35 h (>3 h); CodecOnly needed 2 half-bpw demotions at 12GB
because fixed v121 L25 itself exceeds the isolated L25 ceiling by 326,784 B. Dominance
gate **honest FAIL**, no 40-layer build; protected v113/v95 MD5s and v118/v121/v123
snapshots unchanged, zero calibration leakage, protected assets untouched. All generated
tables/verdict are in `exp_opt124/README.md` via `exp_opt124/scripts/make_tables124.py`.


**exp125 Phase 5C** completed the fast TB_circ L25 bake-off and, on the hard lock rule, built `v125`.
Free Step 0: deterministic WELQ-Engram-v2 full table rebuild + cal_long v2 compact table; wrap G_test (honest 16-step tolerance failure documented in `exp_opt125/README.md`, kernel locked at wrap32); L25 5 recipes (1 pass) winner `F2_P2`. Step 1: 40/40 layers verified from disk, bit_error 0.0, repack equal, byte ceilings met, no sidecars, zero leakage, protected MD5s/snapshots unchanged; native `gemv_col256.hip` TB/fractional dense and fused Top-8 MoE parity passes (cos >=0.999999, rel_L2<=1e-5), resource audits 0 priv/spills across 51 viterbi + 257 gemv-l10 + 249 gemv-l7 functions. Step 2: full Mia-11 showdown and native engine parity/bench/audit: v125 Overall KL 0.057042 / Top-1 94.576% beats both Mia v2-16GB (0.058186 / 94.466%) and Mia v3-16GB (0.060386 / 94.278%) on Overall KL and Top-1, but domain KL wins are **7/11 vs Mia v2-16GB and 8/11 vs Mia v3-16GB**, missing the `>=9/11` domain-win requirement -> **release quality gate HONEST FAIL**; engine parity 128/128, step-0 cos >= 1.000002, graph-vs-eager max|diff| 0.0, live 101.60/97.47/97.05 tok/s at ctx128/2048/8192, peak VRAM 12.899 GiB, 67/67 engine decode functions 0 priv/spills -> **engine gate PASS**. All generated tables/verdict are in `exp_opt125/README.md` via `exp_opt125/scripts/make_tables125.py` from `exp_opt125/results/*.jsonl`.

<!-- EXP126_BEGIN -->
### Qwen4-35B-A3B Phase 6A engine/prefill (exp126: Step 1 fusion, Step 2 chunked prefill, Step 3 FP8/32K/CLI)

**exp126 Phase 6A engine-only PASS** (no checkpoint/quantization changes): Step 1 fused pure-native decode, Step 2 chunked layer-major prefill, Step 3 `max_ctx=32768` + native FP8 E4M3 KV cache + clean `welq.cli`. All rows below are generated from `exp_opt126/results/*.jsonl` by `exp_opt126/make_tables126.py`; full tables, assertions and reproduction commands are in `exp_opt126/README.md`.

| Area | Result |
|---|---|
| Step 1 decode graph wall tok/s (v125 / v121) | 120.50 / 122.43 @ctx128; 116.86 / 118.77 @ctx2048; 115.02 / 117.42 @ctx8192; graph-vs-eager max abs diff 0.0 all 6; exact-FP32 parity 128/128 greedy each |
| Step 1 HIP kernel audit | 431 compiled functions (`qwen4_decode.hip` + `gemv_col256.hip`): 0 priv / 0 VGPR spills / 0 SGPR spills; profile nodes 1076 -> 760 |
| Step 2 `prefill_chunked` 2K / 8K tok/s | v125 c128 1145.4/1278.6, c256 1554.8/1643.9; v121 c128 1155.2/1283.5, c256 1570.2/1649.1; parity cos >= 1.0000015, rel <= 0.000401, 32/32 greedy |
| Step 2 peak VRAM (GiB alloc / reserved) | v125 max 13.567 / 13.590 (<=14.5); v121 max 11.691 / 11.713 (<=12.5) |
| Step 3 FP8 E4M3 KV ctx 2048 | bf16-vs-fp8 prefill logits cos 1.000000, first-step cos 0.999971, KV-cache cos 0.999661, greedy 32/32 |
| Step 3 Mia-11 smoke | bf16 KL 0.058719 vs fp8 KL 0.058984; abs dKL 0.000265 <= 0.001; Top-1 94.907% / 94.926% |
| Step 3 v125 max_ctx 32768 fp8 | ctx16384: prefill 1351.6 tok/s, graph 115.39 tok/s, peak 13.963/13.998 GiB; ctx32768: prefill 1158.3 tok/s, graph 113.28 tok/s, peak 14.735/14.779 GiB (<=15.2) |
| CLI smoke (v125 fp8) | response `William Shakespeare was the author of the play Romeo and Juliet. He was born in`; prefill 23.3 tok/s, decode 120.3 tok/s, peak VRAM 12.903/12.945 GiB |
<!-- EXP126_END -->

<!-- EXP127_BEGIN -->
### Qwen4-35B-A3B Phase 6B fairness calibration / v127 (exp127)

**exp127 Phase 6B — ALL-GREEN PASS.** **Phase 6B (exp127)** built the zero-leakage 4-bucket `cal_bal_qwen4` (800,000 tokens; Code/Diffs/Multi-step Agentic, Math/Formal, Tools JSON, Web/Multi-Turn Chat; 200,000 each; strict row/prompt/normalized-64-char-ngram disjointness vs all 160 MANIFEST conversations), locked the min-max fairness L25 recipe **B2_Fair_25dem** (F2_P2 allocation family, J_bal 0.064086 vs v125 L25 0.064520 and Mia v2 L25 0.063889, max RMS 28.75%, bit_error 0.0, exact 296,781,208 B), and built the 40-layer `welq_qwen4_35b_16gb_v127` checkpoint (TB_circ wrap32, P2B16, WELQ-Engram-v2, v121 INT6 lm_head; GPU text excl./incl. lm_head 12,909,342,720 / 13,291,258,880 B <= 12,909,355,024 / 13,291,275,284, Engram 10,560,236,544 B <= 10,560,240,920, 40/40 layers bit_error 0.0, 490 repack checks, zero sidecars/leakage, protected MD5/snapshots unchanged). Full 116,007-token Mia-11: v127 KL **0.047503** / Top-1 **94.962%** / PPL 2.1311 vs Mia v2-16GB 0.058186/94.466%/2.1519 and Mia v3-16GB 0.060386/94.278%/2.1407 (KL lower by 18.361% / 21.336%; ΔTop-1 +0.496 / +0.684 pp; domain KL wins 11/11 vs v2, 11/11 vs v3, 7/11 vs v125) -> quality release gate **PASS**. Unchanged exp126 engine: exact-FP32 parity **128/128**, graph-vs-eager max|diff| 0.0, heated graph 120.90/116.58/115.03 tok/s @ctx128/2048/8192 bf16 and 114.61 tok/s @ctx32768 fp8 (peak 14.043 GiB), chunk=256 prefill 1566.4 tok/s min at 2K/8K, 431 HIP functions 0 priv/spills -> engine gates **PASS**; overall release verdict **ALL-GREEN PASS**. Full tables/assertions in `exp_opt127/README.md`.

| Area | Result |
|---|---|
| Step 0.1 v125 audit (L0/L10/L20/L25/L30/L35) | 51 demoted 2.0-bpw experts carry 6.23–20.46% Code+Math routing weight mass vs 1.39–4.50% Chat+Tools; full table in `exp_opt127/README.md` |
| Step 0.2 `cal_bal_qwen4` | 4 buckets × 200,000 tokens = 800,000; 64+128+128+128 windows; 3,791 source rows; strict row/prompt/64-char-ngram zero leakage vs 160 MANIFEST convs |
| Step 0.3 L25 fairness lock | `B2_Fair_25dem`: J_bal 0.064086 vs v125 0.064520 / Mia v2 0.063889; max RMS 28.75%; exact 296,781,208 B; bit_error 0.0 |
| Step 1 v127 byte ceilings | excl lm_head 12,909,342,720 B <= 12,909,355,024; incl 13,291,258,880 B <= 13,291,275,284; Engram 10,560,236,544 B <= 10,560,240,920; 40/40 layers bit_error 0.0; 490 repack checks; 0 sidecars |
| Step 2 v127 Mia-11 (116,007 tokens) | KL 0.047503 / Top-1 94.962% / PPL 2.1311; KL 18.361% lower than Mia v2, 21.336% lower than Mia v3; domain KL wins 11/11 vs v2, 11/11 vs v3 |
| Step 2 unchanged engine | exact-FP32 128/128; graph-vs-eager max|diff| 0.0; 120.90/116.58/115.03 tok/s @128/2K/8K bf16; 114.61 tok/s @32K fp8 (peak 14.043 GiB); prefill chunk256 >= 1566.4 tok/s; 431 HIP funcs 0 priv/spills |
<!-- EXP127_END -->

## License

AGPL-3.0 — see `LICENSE`.
