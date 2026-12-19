# exp135 — Phase 8D: Hybrid Suffix + Confidence-Gated MTP Decode (decode/MTP-only)

Decode/MTP engine-only phase: no quantization or checkpoint edits. `welq/engine/qwen4_prefill.py`
is untouched versus exp134 (asserted against commit `bc0c72b`); disk free unchanged
(4.151 GiB); protected v113/v95 MD5s, all six checkpoint snapshots and
`mtp_welq.pt` are unchanged. All tables below are generated from `exp_opt/exp_opt135/results/*.jsonl`
by `scripts/make_tables135.py` with exact cell-parity assertions. **Release gates: ALL-GREEN PASS.**

## Summary
- **Lossless parity (Step 1):** greedy **384/384** exact match on v127 & v128 for fixed K=1..5,
  adaptive (K=1..5, M=2..6) and hybrid suffix+MTP; all 4 code-edit prompts **256/256** exact for
  all 7 modes on both checkpoints. Monte Carlo N=2000 T=0.6 direct + fused K=1 paths TV <= 0.0068,
  top-5 max error <= 0.0068 (thresholds <= 0.03 / <= 0.015), 0 fallbacks.
- **Hybrid decode gate (Step 1):** 24-prompt hybrid beats fixed K=2 on both checkpoints/temperatures
  and clears targets: v127 T0 **168.39** tok/s (>=168), v127 T0.6
  **168.95** (>=164), v128 T0 **176.15** (>=176),
  v128 T0.6 **174.47** (>=172); code-edit hybrid **216.4 / 226.1 / 240.3 / 211.0** tok/s (>=210).
- **Memory / serving / audit (Step 2–3):** v127 32K FP8 MTP peak reserved **15.0898 GiB**
  (<=15.2); B=4 ctx128 regression **-0.914% / -0.070%**
  (>=318 tok/s gate); HIP audit **630 functions, 0 private / 0 spills**; pytest
  **28 passed, 0 failed** (26 fast + 2 GPU);
  live `welq serve` SSE with new flags PASS; 0 forbidden runtime imports.

## Implementation highlights
- `qwen4_mtp.py`: sequential confidence-gated drafting K=1..Kmax with `CONF_OFFSETS` (greedy base
  `--mtp-conf-thresh 0.94`; sampled path uses +0.05 calibrated shift => 0.99), M=2..6 verify dispatch,
  sampled native sampling with per-draft confidence, suffix-aware deferral.
- `suffix_draft.py`: zero-VRAM rolling n-gram suffix index (defaults sizes 32/24, min_n=24, min_cont=4,
  2-miss cooldown, 32-step low-accept penalty).
- `qwen4_verify.py` + `qwen4_decode.hip`: M=2..6 verify, batched two-kernel GDN rollback from backup
  state (pointer-table batched across 30 GDN layers) with exact rollback graphs, shared verify backup
  tensors across M objects, `filter_desc_rows` out_conf write fixed to nullptr (native rejection bugfix).
- `qwen4_spec.py` / `server.py` / `cli.py`: hybrid greedy/sampled steps, lazy MTP front catch-up during
  suffix copy runs, `--mtp-conf-thresh`, `--mtp-kmax`, `--suffix-draft`, `--draft-k 1..5`.

## Step 1 — lossless parity, Monte Carlo and 24-prompt benchmark

### Table 1 — exact greedy parity (3 prompts x 128 tokens = 384)

| ckpt | mode | exact greedy tokens | suffix proposal rounds | status |
| --- | --- | --- | --- | --- |
| v127 | fixed_K1 | 384/384 | 0 | PASS |
| v127 | fixed_K2 | 384/384 | 0 | PASS |
| v127 | fixed_K3 | 384/384 | 0 | PASS |
| v127 | fixed_K4 | 384/384 | 0 | PASS |
| v127 | fixed_K5 | 384/384 | 0 | PASS |
| v127 | adaptive | 384/384 | 0 | PASS |
| v127 | hybrid | 384/384 | 1 | PASS |
| v128 | fixed_K1 | 384/384 | 0 | PASS |
| v128 | fixed_K2 | 384/384 | 0 | PASS |
| v128 | fixed_K3 | 384/384 | 0 | PASS |
| v128 | fixed_K4 | 384/384 | 0 | PASS |
| v128 | fixed_K5 | 384/384 | 0 | PASS |
| v128 | adaptive | 384/384 | 0 | PASS |
| v128 | hybrid | 384/384 | 3 | PASS |

### Table 2 — exact code-edit prompt parity (4 prompts x 64 tokens = 256)

| ckpt | mode | exact code-edit tokens | suffix accepted/drafted | status |
| --- | --- | --- | --- | --- |
| v127 | fixed_K1 | 256/256 | 0/0 | PASS |
| v127 | fixed_K2 | 256/256 | 0/0 | PASS |
| v127 | fixed_K3 | 256/256 | 0/0 | PASS |
| v127 | fixed_K4 | 256/256 | 0/0 | PASS |
| v127 | fixed_K5 | 256/256 | 0/0 | PASS |
| v127 | adaptive | 256/256 | 0/0 | PASS |
| v127 | hybrid | 256/256 | 37/40 | PASS |
| v128 | fixed_K1 | 256/256 | 0/0 | PASS |
| v128 | fixed_K2 | 256/256 | 0/0 | PASS |
| v128 | fixed_K3 | 256/256 | 0/0 | PASS |
| v128 | fixed_K4 | 256/256 | 0/0 | PASS |
| v128 | fixed_K5 | 256/256 | 0/0 | PASS |
| v128 | adaptive | 256/256 | 0/0 | PASS |
| v128 | hybrid | 256/256 | 42/45 | PASS |

### Table 3 — Monte Carlo T=0.6 distribution parity (N=2000)

| ckpt | path | N | TV | top-5 err max | accept rate | fallbacks | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v127 | direct_native | 2000 | 0.002517 | 0.002517 | - | 0 | PASS |
| v127 | fused_spec_k1_native | 2000 | 0.003983 | 0.003983 | 0.7570 | 0 | PASS |
| v128 | direct_native | 2000 | 0.006836 | 0.006836 | - | 0 | PASS |
| v128 | fused_spec_k1_native | 2000 | 0.006109 | 0.006109 | 0.4860 | 0 | PASS |

### Table 4 — 24-prompt + 4 code-edit decode gate (n=64 after warmup; paired sampler stream per prompt)

| ckpt | temp | fixed K=2 tok/s | adaptive tok/s | hybrid tok/s | target tok/s | code-edit hybrid tok/s | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v127 | T0 | 160.41 | 168.65 | 168.39 | 168.0 | 216.37 | PASS |
| v127 | T0.6 | 160.12 | 168.96 | 168.95 | 164.0 | 226.07 | PASS |
| v128 | T0 | 171.04 | 176.49 | 176.15 | 176.0 | 240.29 | PASS |
| v128 | T0.6 | 174.21 | 174.97 | 174.47 | 172.0 | 210.99 | PASS |

### Table 5 — 24-prompt Mia-11 smoke throughput by category (tok/s)

| ckpt | temp | mode | Overall | Code/Diff/Agentic | Tools/JSON | Math | Chat |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v127 | T0 | fixed_k2 | 160.41 | 160.42 | 161.70 | 176.67 | 152.85 |
| v127 | T0 | conf_k1_5 | 168.65 | 169.81 | 166.72 | 192.95 | 162.60 |
| v127 | T0 | hybrid_suffix_conf | 168.39 | 169.29 | 166.55 | 192.68 | 162.44 |
| v127 | T0.6 | fixed_k2 | 160.12 | 171.20 | 157.14 | 180.90 | 147.09 |
| v127 | T0.6 | conf_k1_5 | 168.96 | 181.74 | 165.85 | 188.50 | 154.86 |
| v127 | T0.6 | hybrid_suffix_conf | 168.95 | 181.87 | 165.78 | 188.41 | 154.85 |
| v128 | T0 | fixed_k2 | 171.04 | 177.28 | 172.18 | 174.39 | 161.78 |
| v128 | T0 | conf_k1_5 | 176.49 | 180.70 | 174.64 | 196.05 | 168.84 |
| v128 | T0 | hybrid_suffix_conf | 176.15 | 180.38 | 174.49 | 195.80 | 168.15 |
| v128 | T0.6 | fixed_k2 | 174.21 | 181.09 | 173.50 | 187.37 | 164.12 |
| v128 | T0.6 | conf_k1_5 | 174.97 | 185.30 | 172.09 | 197.47 | 161.96 |
| v128 | T0.6 | hybrid_suffix_conf | 174.47 | 183.13 | 172.06 | 197.39 | 162.17 |

### Table 6 — overall MTP efficiency metrics (24-prompt Mia-11 smoke)

| ckpt | temp | mode | Overall tok/s | tau | accept % | mean K | suffix hit % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v127 | T0 | fixed_k2 | 160.41 | 2.473 | 73.7 | 2.00 | 0.00 |
| v127 | T0 | conf_k1_5 | 168.65 | 2.820 | 79.3 | 2.27 | 0.00 |
| v127 | T0 | hybrid_suffix_conf | 168.39 | 2.820 | 79.3 | 2.27 | 0.00 |
| v127 | T0.6 | fixed_k2 | 160.12 | 2.494 | 74.7 | 2.00 | 0.00 |
| v127 | T0.6 | conf_k1_5 | 168.96 | 3.098 | 73.5 | 2.82 | 0.00 |
| v127 | T0.6 | hybrid_suffix_conf | 168.95 | 3.098 | 73.5 | 2.82 | 0.00 |
| v128 | T0 | fixed_k2 | 171.04 | 2.527 | 76.4 | 2.00 | 0.00 |
| v128 | T0 | conf_k1_5 | 176.49 | 2.794 | 80.5 | 2.20 | 0.00 |
| v128 | T0 | hybrid_suffix_conf | 176.15 | 2.784 | 80.3 | 2.20 | 0.49 |
| v128 | T0.6 | fixed_k2 | 174.21 | 2.563 | 78.1 | 2.00 | 0.00 |
| v128 | T0.6 | conf_k1_5 | 174.97 | 3.015 | 74.4 | 2.67 | 0.00 |
| v128 | T0.6 | hybrid_suffix_conf | 174.47 | 2.995 | 74.0 | 2.66 | 0.22 |

## Step 2 — HIP audit, VRAM, batching regression, pytest and assets

### Table 7 — HIP resource audit (`-Rpass-analysis=kernel-resource-usage`)

| HIP source | compiled functions | private >0 | VGPR/SGPR spills | status |
| --- | --- | --- | --- | --- |
| qwen4_decode.hip | 324 | 0 | 0 | PASS |
| gemv_col256.hip | 306 | 0 | 0 | PASS |
| **total** | 630 | 0 | 0 | PASS |

### Table 8 — Step 2/3 gates

| gate | result | threshold | status |
| --- | --- | --- | --- |
| v127 ctx32768 fp8 MTP peak reserved | 15.0898 GiB | &lt;= 15.2 GiB | PASS |
| B=4 ctx128 replicated v127 | 318.467 tok/s (-0.914%) | &gt;= 318 / &gt;= -1% | PASS |
| B=4 ctx128 replicated v128 | 321.373 tok/s (-0.070%) | &gt;= 318 / &gt;= -1% | PASS |
| pytest fast + GPU | 26 fast + 2 GPU passed, 0 failed | fast &lt; 30s; 100% pass | PASS |
| live v127 SSE server flags | status 200, 64 tokens, done=True | healthy SSE response | PASS |
| source audit / disk | 43 files; 0 forbidden; free 4.151 GiB | 0 runtime imports; disk unchanged | PASS |

### Table 9 — protected assets

| protected asset | bytes/state | gate | status |
| --- | --- | --- | --- |
| v113 | 1742165501 B md5 92dadb945c5f714ed405a3332179406d | unchanged | PASS |
| v95 | 1742135475 B md5 d61571d4b6bd044944ffb57624b7d65d | unchanged | PASS |
| mtp_welq.pt | 452803836 B md5 3daf20e4f3618781fcfceda39dbce2e9 | unchanged | PASS |
| v127 | 47 files / 23852860932 B | byte/mtime snapshot | PASS |
| v128 | 47 files / 21839502200 B | byte/mtime snapshot | PASS |
| v125 | 47 files / 23852612786 B | byte/mtime snapshot | PASS |
| v121 | 48 files / 9880105810 B | byte/mtime snapshot | PASS |
| v118 | 48 files / 9878130047 B | byte/mtime snapshot | PASS |
| v123 | 48 files / 11893312491 B | byte/mtime snapshot | PASS |

## Notes and honest methodology
- Quantization and checkpoints were not modified; prefill is out of scope and `qwen4_prefill.py` is
  byte-identical to exp134 (`git diff bc0c72b -- welq/engine/qwen4_prefill.py` empty).
- Benchmark methodology: 24 frozen Mia-11 smoke prompts + 4 code-edit prompts, 64 target tokens after
  16-token heated decode, paired seed per prompt across modes (native sampler counter reset at prompt
  start) so fixed/adaptive/hybrid see the same random stream. Margins on the T0 hybrid absolute targets
  are small (v127 +0.39, v128 +0.15 tok/s) because sampled thresholds and suffix guards were locked to
  lossless settings; code-edit hybrid means clear >=210 on both temperatures and checkpoints.
- Reproduce: scripts in `exp_opt/exp_opt135/scripts/` (`step1_lossless135.py`, `step1_bench135.py`,
  `step2_audit135.py`, `step2_vram135.py`, `step2_b4reg135.py`, `step3_pytest135.py`,
  `step3_source_audit135.py`, `step3_server135.py`, `protected_md5_135.py`, `make_tables135.py`).
