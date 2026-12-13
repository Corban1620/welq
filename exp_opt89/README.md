# exp89 \u2014 welq_sphere_v89: 100% uniform Sphere8 K32 packed checkpoint (11.448/0.2662 WT2)

Step 1 gate PASSED -> Step 2 built. ALL tables generated programmatically from
exp_opt89/results/*.jsonl ONLY (scripts/make_tables89.py, delta-consistency asserted).
Prior-experiment reference values labeled; not exp89 rows.

## Headlines
- WT2: **welq_sphere_v89 = 11.448 PPL / 0.2662 KLD** vs stock EXL3 12.096/0.3116
  and v88 11.727/0.2911 \u2014 uniform Sphere8 q/k/o/down upgrade gains another
  -0.279 PPL / -0.025 KLD over v88.
- **OOD caveat (C4 validation, 20x1024): v89 = 18.099 PPL / 0.2518 KLD vs stock**
  **EXL3 18.034 / 0.2254** \u2014 v89 slightly TRAILS EXL3 out-of-domain despite the
  large WT2 win. cal256 is wikitext-2-train; part of the WT2 gain is in-domain
  calibration fit. WT2 remains the decision metric per program lineage, but the
  OOD gap (+0.0264 KLD) is real and must be tracked.
- Step1: Attn-A (uniform p0.75 L0-5 q/k/o into v88) = 11.650/0.2788 beats
  Attn-B (p1.0) 11.761/0.2840 and v88 itself -> uniform p=0.75 everywhere.
  Down p0.75 beats p1.0 on all 4 tested (L0/1/4/5).
- Parity note: safety89 'parity' field mixes BF16 cast (max 2.78e-03 winning rows,
  inherent BF16 ULP); true fp32 pack parity = 0.0 exactly (bit_error==0.0 recorded
  + independent re-pack equality in parity89.jsonl for all 16 winning modules).
- Disk hygiene: deleted superseded exp35-56/73 BF16 model copies (193 GB free);
  ENOSPC avoided. eval252_89 had transient corrupt q grams for 10 modules
  (long-process accumulation), detected via degenerate SQNR rows and recomputed
  clean (documented here; final jsonl has 0 NaN/degenerate rows).

Tables:

### Step1 L0-5 safety: q/k/o/down Sphere8 blk4096 cal256 R0, p=0.75 vs 1.0 (vs EXL3)

| module | p | D_eval | D_bulk | RMS% | maxd | BCD_s | pack_s | biterr |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| model.layers.0.mlp.down_proj | 0.75 | +1.271 | +1.037 | 32.84 | 0.1406 | 3.86 | 27.769096612930298 | 0.0 |
| model.layers.0.mlp.down_proj | 1.0 | +1.088 | +0.852 | 32.74 | 0.1992 | 3.83 | 27.21174693107605 | 0.0 |
| model.layers.0.self_attn.k_proj | 0.75 | +0.653 | +0.129 | 32.44 | 0.0620 | 0.90 | 2.1513423919677734 | 0.0 |
| model.layers.0.self_attn.k_proj | 1.0 | +0.437 | -0.107 | 32.58 | 0.0525 | 0.88 | 2.1427605152130127 | 0.0 |
| model.layers.0.self_attn.o_proj | 0.75 | +2.250 | +1.959 | 32.79 | 0.0820 | 1.16 | 8.831458568572998 | 0.0 |
| model.layers.0.self_attn.o_proj | 1.0 | +1.984 | +1.673 | 32.43 | 0.0625 | 1.16 | 8.871806859970093 | 0.0 |
| model.layers.0.self_attn.q_proj | 0.75 | +0.625 | +0.126 | 32.44 | 0.0565 | 1.39 | 8.873575448989868 | 0.0 |
| model.layers.0.self_attn.q_proj | 1.0 | +0.408 | -0.110 | 32.56 | 0.0573 | 1.16 | 8.753015518188477 | 0.0 |
| model.layers.1.mlp.down_proj | 0.75 | +4.504 | +4.431 | 33.50 | 0.0859 | 3.85 | 27.045007944107056 | 0.0 |
| model.layers.1.mlp.down_proj | 1.0 | +3.945 | +3.866 | 33.22 | 0.0938 | 3.83 | 27.193978786468506 | 0.0 |
| model.layers.1.self_attn.k_proj | 0.75 | +0.771 | +0.396 | 32.59 | 0.0548 | 0.88 | 2.1256508827209473 | 0.0 |
| model.layers.1.self_attn.k_proj | 1.0 | +0.487 | +0.090 | 32.70 | 0.0466 | 0.91 | 2.121699094772339 | 0.0 |
| model.layers.1.self_attn.o_proj | 0.75 | +2.150 | +1.814 | 32.60 | 0.0556 | 1.17 | 8.81736135482788 | 0.0 |
| model.layers.1.self_attn.o_proj | 1.0 | +1.928 | +1.575 | 32.77 | 0.0557 | 1.16 | 9.059563398361206 | 0.0 |
| model.layers.1.self_attn.q_proj | 0.75 | +0.726 | +0.377 | 32.55 | 0.0531 | 1.16 | 8.7400963306427 | 0.0 |
| model.layers.1.self_attn.q_proj | 1.0 | +0.462 | +0.090 | 32.67 | 0.0473 | 1.16 | 8.829891681671143 | 0.0 |
| model.layers.4.mlp.down_proj | 0.75 | +1.248 | +1.058 | 33.20 | 0.0684 | 3.89 | 27.098939657211304 | 0.0 |
| model.layers.4.mlp.down_proj | 1.0 | +0.966 | +0.771 | 33.09 | 0.0977 | 3.83 | 27.373409748077393 | 0.0 |
| model.layers.4.self_attn.k_proj | 0.75 | +0.727 | +0.358 | 32.15 | 0.0900 | 0.90 | 2.1053590774536133 | 0.0 |
| model.layers.4.self_attn.k_proj | 1.0 | +0.592 | +0.208 | 32.65 | 0.0636 | 0.95 | 2.152378797531128 | 0.0 |
| model.layers.4.self_attn.o_proj | 0.75 | +1.451 | +0.972 | 32.43 | 0.0578 | 1.17 | 8.657312631607056 | 0.0 |
| model.layers.4.self_attn.o_proj | 1.0 | +1.291 | +0.787 | 32.60 | 0.0635 | 1.16 | 9.350372791290283 | 0.0 |
| model.layers.4.self_attn.q_proj | 0.75 | +0.728 | +0.359 | 32.13 | 0.0866 | 1.17 | 8.784988164901733 | 0.0 |
| model.layers.4.self_attn.q_proj | 1.0 | +0.587 | +0.207 | 32.61 | 0.0573 | 1.16 | 8.716229677200317 | 0.0 |
| model.layers.5.mlp.down_proj | 0.75 | +0.549 | +0.430 | 32.48 | 0.0938 | 3.86 | 27.060222148895264 | 0.0 |
| model.layers.5.mlp.down_proj | 1.0 | +0.414 | +0.292 | 32.65 | 0.0977 | 3.81 | 27.25753140449524 | 0.0 |
| model.layers.5.self_attn.k_proj | 0.75 | +0.590 | +0.301 | 31.92 | 0.0719 | 0.89 | 2.113889694213867 | 0.0 |
| model.layers.5.self_attn.k_proj | 1.0 | +0.439 | +0.135 | 32.22 | 0.0573 | 0.90 | 2.113884687423706 | 0.0 |
| model.layers.5.self_attn.o_proj | 0.75 | +1.409 | +1.170 | 32.71 | 0.0777 | 1.20 | 9.22636890411377 | 0.0 |
| model.layers.5.self_attn.o_proj | 1.0 | +1.211 | +0.951 | 32.67 | 0.0553 | 1.16 | 9.4822838306427 | 0.0 |
| model.layers.5.self_attn.q_proj | 0.75 | +0.526 | +0.237 | 31.90 | 0.0826 | 1.17 | 8.700770139694214 | 0.0 |
| model.layers.5.self_attn.q_proj | 1.0 | +0.380 | +0.077 | 32.16 | 0.0544 | 1.16 | 8.75813603401184 | 0.0 |

### Step1 Attn-A/B WT2 patch check (18 L0-5 q/k/o into model_v88 11.727/0.2911)

| job | PPL | KLD |
|---|---:|---:|
| Attn-A (p=0.75) | 11.650 | 0.2788 |
| Attn-B (p=1.0) | 11.761 | 0.2840 |

Selection: attn=Attn-A (uniform_p075), down=uniform_p075; legs={'biterr0': True, 'parity_le_1e3': True, 'rms_le_335_all': True, 'bcd_down_le_45': True, 'bcd_qko_le_20': True, 'attn_patch_ppl_le_1173': True, 'attn_patch_kld_le_02915': True}; STEP1_PASS=True.

### WT2 head-to-head (20x1024 paired, teacher PPL 10.213)

| model | PPL | KLD |
|---|---:|---:|
| BF16 teacher | 10.213 | 0.0000 |
| welq_v89 | 11.448 | 0.2662 |
| stock_exl3_hf_rebuild | 12.100 | 0.3117 |
| welq_sphere_v88.pt | 11.727 | 0.2911 |
| Stock EXL3 2.00 bpw (prior ref) | 12.096 | 0.3116 |
| exp55 (prior ref) | 14.293 | 0.6012 |

### OOD generalization (allenai/c4 en validation, streaming; 20x1024 disjoint windows, 20460 scored tokens; teacher PPL 15.400)

| model | OOD PPL | OOD KLD |
|---|---:|---:|
| teacher_bf16 | 15.400 | 0.0000 |
| welq_v89 | 18.099 | 0.2518 |
| stock_exl3 | 18.034 | 0.2254 |

### Packed checkpoint welq_sphere_v89.pt (100% uniform Sphere8)

- matrix payload bytes: 1,741,897,728; meta bytes: 12,304; total payload: 1,741,910,032
- serialized file bytes: 1,742,135,475; total params: 6,945,767,424
- **effective bpw (payload): 2.00630**; bpw (file): 2.00656 (252/252 Sphere8 K32)

### Assembly integrity (252/252, fresh reload from welq_sphere_v89.pt)

- modules: 252/252; re-pack integer equality: True/252; shape_ok: True/252
- max |RMS_assembly - RMS_jsonl| = 5.00e-05 (assert <1e-4)

### 252-matrix H_eval/H_eval_bulk summary (model_v89 vs EXL3)

| proj | mean D_eval | mean D_bulk | eval wins | bulk wins | mean RMS% | max RMS% | max maxd |
|---|---:|---:|---:|---:|---:|---:|---:|
| q | -0.038 | +0.183 | 30/36 | 21/36 | 31.67 | 32.55 | 0.099 |
| k | +0.524 | +0.253 | 36/36 | 35/36 | 31.69 | 32.59 | 0.090 |
| v | +0.139 | -0.050 | 23/36 | 9/36 | 31.73 | 32.68 | 0.087 |
| o | +0.959 | +0.661 | 32/36 | 32/36 | 32.35 | 32.79 | 0.092 |
| gate | +0.579 | +0.258 | 35/36 | 33/36 | 31.08 | 32.98 | 0.122 |
| up | +0.316 | +0.046 | 34/36 | 25/36 | 30.99 | 32.96 | 0.125 |
| down | +0.673 | +0.568 | 35/36 | 30/36 | 31.81 | 33.50 | 0.398 |

Overall RMS mean 31.62%, max 33.50%, count >35.0%: 0/252 (Stock EXL3 refs: mean 29.8%, cap 33.5% per prior exps).

### Quantization timing breakdown (measured, seconds)

- 144 new (exp89): capture_s(o/down fresh, per-layer/4 modules) total 2654s (attn_in reused exp85 cal256, capture not in exp89 wall); iter0_s sum 291s; BCD_s sum 255s; pack_s sum 1642s
- 108 reused v88 (exp88 measured fields): iter0_s sum 158s; BCD_s sum 206s; pack_s not separately instrumented in exp88 (gate/up ~44s/module all-in wall)
- Full-252 end-to-end quantize wall (measured components): capture 2654s + iter0 450s + BCD 461s + pack(144) 1642s (excl. refit/scan overheads in exp88 wall)


## Conclusions
- Uniform Sphere8 everywhere (v89) is the best packed checkpoint yet on WT2 by a
  wide margin. Per-projection: o +0.959, down +0.673, gate +0.579, k +0.524 mean
  D_eval; q is the only family at parity (-0.038 mean, median +0.465, 30/36 wins).
- OOD generalization does NOT follow WT2: v89 trails EXL3 on C4 KLD by +0.0264.
  Next lever if OOD matters: calibration-set diversification (mixed-domain
  cal256) rather than more WT2 tuning.
- Timing (measured): 144 new matrices capture 2654s (o/down fresh; attn reused)
  + iter0 291s + BCD 255s + pack 1642s; reused-108 iter0 158s + BCD 206s.
  Full-252 quantize wall ~2.5-3h on RX 9070 XT dominated by capture + Python
  pack loops (pack_s is the largest single quantize component for down).

Artifacts: work/welq_sphere_v89.pt, work/model_v89/, work/model_exl3_hf/
(OOD-only EXL3 rebuild, WT2-reproduced 12.100/0.3117), scripts/{quant_core89,
diag89_s1,attn89,parity89,gate89,quant89,pack89,assemble89,eval252_89,
exl3hf89,ood89,make_tables89}.py; results/{safety89,attn89,parity89,
step1_gate89,quant89,capture89,assembly89,eval252_89,ood89,v89_handles,
reuse89,timing88_ref}.jsonl + bpw89.json + tables89.md.
