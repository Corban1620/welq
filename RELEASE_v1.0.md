# WELQ v1.0.0 — Three-Family Unification Release

Native gfx1201 inference engine, CLI and OpenAI-compatible server for strictly-packed, zero-pickle WELQ checkpoints. WELQ v1.0.0 locks **NemoChonk-Nano-95B-A7B**, **Nemotron-Cascade-3-30B-A3B**, and **Muse-Glimmer-1.5-30B** on a single clean runtime surface.

**Release gate verdict: PASS — 100% of the cross-family gates in `exp_opt/exp_opt166/results/gates166.json` pass; `v1.0.0` is tagged and pushed.** Authoritative asset manifest: [`exp_opt/exp_opt166/results/v1_0_manifest.json`](exp_opt/exp_opt166/results/v1_0_manifest.json). Evidence: [`exp_opt/exp_opt166/README.md`](exp_opt/exp_opt166/README.md).

## Hardware / software requirements

- AMD Radeon RX 9070 XT, 16 GB VRAM, `gfx1201` (RDNA4); 32 GB DDR5 host RAM.
- Python 3.14.10, PyTorch `2.15.0+rocm10.2.0`, HIP `7.17.26434`; Linux.
- No vendor edits; engine patch contract remains pinned to `ba4019097d2b117145d1830500af6686980c48e5`.

## Locked model families

| Family | Locked checkpoints | Release role |
|---|---|---|
| **NemoChonk-Nano-95B** | `exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_{2.50,2.80,3.00}bpw` | Sparse MoE 95B; frozen v146 reference + exp153 INT8 DFlash-2 drafter |
| **Nemotron-Cascade-3-30B-A3B** | `exp_opt/exp_opt151/work/ckpt/welq_nemotron_cascade3_30b_{2.0,2.25,2.5}bpw` | Hybrid Mamba-2/MoE/attention; strict `pos>16384` 64-split engine gate |
| **Muse-Glimmer-1.5-30B** | `exp_opt/exp_opt138/work/welq_muse_glimmer_30b_2.5bpw` + `welq_muse_assistant_4bpw` | Dense 30B; staged M=16 + Lookup, lossless SWA-ring-safe WMMA |

### NemoChonk-Nano-95B locked assets

| Tier | Text bytes | Exact ceiling B | Slack B | SHA256SUMS |
|---|---:|---:|---:|---|
| 2.50 | 31,002,134,974 | 31,002,202,991 | 68,017 | 51/51 verified |
| 2.80 | 34,383,792,574 | 34,383,875,730 | 83,156 | 51/51 verified |
| 3.00 | 36,839,033,278 | 36,839,048,866 | 15,588 | 51/51 verified |

Frozen v146 reference: `exp_opt/exp_opt146/work/welq_nemochonk_v146` (28,142,828,818 B <= 28,162,207,394 B). Frozen DFlash-2 INT8: `exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8`, `972,815,744` B, SHA256 `6e0eab34…` / MD5 `1c0a377f…`.

| Tier | 11d Mean KL | Median KL | Top-1 % | PPL | WT2 PPL | WT2 Med KL |
|---|---:|---:|---:|---:|---:|---:|
| 2.50 | 0.012877 | 0.000575 | 97.010 | 1.8866 | 7.0750 | 0.022990 |
| 2.80 | 0.008016 | 0.000343 | 97.546 | 1.8865 | 6.9232 | 0.013698 |
| 3.00 | 0.005871 | 0.000261 | 97.933 | 1.8848 | 6.8546 | 0.010014 |

Engine (fresh exp166 gate; exp163 full release evidence): lossless lookup/dflash/auto **128/128 each** all tiers, graph-vs-eager **0.0**, exact-FP32 64/64 min cos `>=0.9999998` (exp163); matched-suite auto canonical/median T1 `65.51/65.08`, `55.51/54.64`, `48.62/48.17` tok/s vs K0 `60.98/59.86`, `52.39/51.19`, `43.41/46.48`; fresh K0 128/2K/8K `81.60/77.85/78.68`, `70.10/67.94/70.30`, `67.28/65.62/67.35`; fresh prefill2k `1755.31/1687.28/1394.48`; spec peak `<=14.7402 GiB`, T3=0; explicit 3.00 dflash **151.34 tok/s**. exp163 full 32K NIAH 3/3 and FP32 parity remain locked evidence.

### Cascade-3 locked assets

| Tier | Text bytes | Exact ceiling B | Slack B | SHA256SUMS |
|---|---:|---:|---:|---|
| 2.0 | 8,923,007,800 | 8,923,713,236 | 705,436 | 63/63 verified |
| 2.25 | 9,919,879,480 | 9,919,961,300 | 81,820 | 63/63 verified |
| 2.5 | 10,916,150,300 | 10,916,209,364 | 59,064 | 63/63 verified |

| Tier | Mean KL | Median KL | Top-1 % | PPL |
|---|---:|---:|---:|---:|
| 2.0 | 0.092257 | 0.011006 | 90.733 | 2.1966 |
| 2.25 | 0.079048 | 0.009038 | 91.399 | 2.1967 |
| 2.5 | 0.068308 | 0.007802 | 91.942 | 2.1884 |

Strict Mean-KL ladder `3.0 < 2.5 < 2.25 < 2.0` passes; quality vs Honkware SC is an honest fail (2.5 KL 0.068308 vs 0.044402; 2.0 KL 0.092257 vs 0.091834). Engine: exp151 128/128 exact-FP32 parity all tiers; exp164 strict `pos>16384` 64-split gate with graph-vs-eager 0.0 at 128/2K/8K/16384/16385/20K/32K, K0 ~130-136/128-134/125-130 tok/s at 128/2K/8K, 16K/24K/32K ~125/120/116 tok/s on 2.0; exp166 wires shared lossless Lookup fast-verify (`auto/dflash->lookup/lookup/off`).

### Muse-Glimmer-1.5 locked assets

Muse 2.5 bpw text excl-vision tensor bytes **11,577,705,728** <= exact ceiling **11,578,571,140** (slack 865,412); 52 layers / 416 matrices `bit_error=0`, 416/416 repack, zero sidecars, 55/55 SHA256SUMS verified. Assistant 4.0 bpw: `1,547,521,236` B <= 1,986,422,374 B limit, SHA256 `b8d7a90a…`.

| Model | Mean KL | Median KL | Top-1 % | PPL | Domain KL wins |
|---|---:|---:|---:|---:|---:|
| Honkware EXL3 2.5bpw | 0.103197 | 0.004165 | 92.568 | 2.2438 | — |
| WELQ Muse 2.5bpw | **0.091895** | **0.003482** | **92.720** | 2.3317 | 10/11 |

Engine (fresh exp166 gate): `muse_attn_wmma_mr_v2_launch` fixes SWA-ring wrap at `pos+MR>2048`; lossless greedy 256/256 all 5 modes, long-context pos=2048 64/64 x5, MC N=2000 T=1.0 TV <=0.009954, MR8 40/40 / MR16 64/64, staged M=16 5/5 parity; real-prompt T=0/T=1 `auto` **61.03/63.17** and **56.38/58.51** tok/s vs K0 **42.14** and **41.80**; copy T=0 **158.45/165.88**, T=1 **110.63/114.09** (honest near-miss vs 115); 64K INT4 peak reserved 8.998 GiB.

## Unified v1.0.0 engine surface

- **Shared speculation core `welq/spec/`**: `lookup.py` (universal exact-anchor ladder strong>=6, short/fuzzy caps, confirmation/cooldown/fail-suppression/efficiency guard, rolling break-even M=1 guard, exact point-mass and distributional acceptance) + `policy.py` (single raw-headroom resolver `raw = max(0, budget - reserved - safety - dflash_footprint)`, `auto -> lookup` iff raw `<1.0 GiB`, aliases `dflash2/dmtp->dflash`, `none/None->off`, uniform telemetry).
- **All families wired**: NemoChonk delegates `nemochonk_dflash_spec.py` policy/lookup/guard to `welq/spec`; Muse delegates via thin `muse_spec.py` wrapper and shared guards; Cascade-3 exposes `NemotronLookupSession` + `nemotron_engine.py spec_mode` using shared policy/lookup while preserving its strict >16K graph gate and contiguous recurrent snapshot/restore.
- **Zero-pickle runtime**: all production `welq/` paths use safetensors/safe_load; legacy pickle `.pt` loaders were removed from production (`load_pt_struct` rejects them cleanly), zero `torch.load`/`torch.save` calls in `welq/`, zero pickled artifacts in release/exp166.
- **Zero-config CLI & uniform health**: `welq --version` = `welq 1.0.0`; `welq info <ckpt> [--json]`; `welq run|bench|serve <ckpt>` auto-detects NemoChonk / Cascade-3 / Muse from checkpoint metadata without family flags. All three server adapters expose identical `/health` fields: `family`, `version`, `requested_spec_mode`, `resolved_spec_mode`, `raw_post_dflash_headroom_gib`, `lookup_enabled`, `dflash_loaded`, `lookup_stats`; `--spec-mode auto|dflash|lookup|off`.

## Quickstart (zero-config)

```bash
pip install -e .
welq --version
welq info exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw --json
welq run exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw --offload tiered \
  --vram-budget-gb 14 --ram-budget-gb 32 --spec-mode auto --max-tokens 64 \
  --prompt "Explain why the sky is blue."
welq bench exp_opt/exp_opt151/work/ckpt/welq_nemotron_cascade3_30b_2.0bpw \
  --spec-mode auto --max-tokens 32
welq run exp_opt/exp_opt138/work/welq_muse_glimmer_30b_2.5bpw \
  --spec-mode auto --max-tokens 32 --prompt "Hello"
```

```bash
# OpenAI-compatible server (SSE + non-streaming); family auto-detected
welq serve exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw \
  --offload tiered --vram-budget-gb 14 --ram-budget-gb 32 \
  --spec-mode auto --host 127.0.0.1 --port 8080 --max-ctx 32768
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"stream":true,"max_tokens":64}'
```

Speculation policy: raw physical post-DFlash VRAM headroom (`WELQ_DYN_T1_BUDGET_GIB` default 14.80, 64 MiB safety, DFlash footprint 0.95 GiB NemoChonk / 2.30 GiB Muse; Cascade has no DFlash drafter so `auto`/`dflash` resolve to lossless Lookup). Explicit modes always override auto. Threshold override: `WELQ_SPEC_AUTO_LOOKUP_HEADROOM_GIB` (and Muse `WELQ_MUSE_SPEC_AUTO_LOOKUP_HEADROOM_GIB`); threshold default 1.0 GiB.

## Honest limitations (preserved from exp162 / exp164 / exp165)

- **NemoChonk quality is locked HONEST PARTIAL**: 2.50 loses WT2 PPL/median KL to sc260 (`7.0750` vs `6.9534`; `0.022990` vs `0.022185`) and WT2 PPL to v146 (`7.0516`); 3.00 loses only WT2 PPL to sc312 (`6.8546` vs `6.8005`) while winning all other metrics and domains; all 11-domain Mean/Median/Top-1 and byte ceilings pass.
- **Cascade-3 quality vs Honkware SC is HONEST FAIL** for locked exp151 (`2.5` KL `0.068308` vs `0.044402`; `2.0` `0.092257` vs `0.091834`), while the strict Mean-KL ladder and engine gates pass. exp164's 2D zero-padding Hadamard quantizer/ReLU² Stage-3 repair was validated at kernel/parity level but **rejected on honest quality** (0/9 metric wins; 32K NIAH 0/3) and its checkpoints were removed; the full 5,888-expert 2D-Hadamard re-encode remains open. The strict `pos>16384` engine gate and contiguous recurrent snapshot/restore from exp164 Part A are retained on the locked exp151 checkpoint.
- **Muse-Glimmer quality is HONEST FAIL on PPL** (`2.3317` vs Honkware `2.2438`) while winning Mean KL/Median KL/Top-1 (10/11 domain KL wins). The exp165 SWA-ring bug fix supersedes exp148's corrupted 2K/8K high-tau M16 probe numbers; fresh exp166 copy T=1 emitted throughput `114.09 tok/s` is 0.8% below 115 (`110.63` requested; exp165 run 114.8/111.3), DFlash draft latency remains ~14.4 ms, and M16 verify ~62-64 ms (two MR8 passes).
- **No checkpoint was rebuilt, re-quantized or modified by v1.0 unification.** Protected assets verified unchanged; zero downloads; free disk >=280 GiB.
- `exp_opt/exp_opt101/scripts/quant101.py` remains an unrelated dirty working-tree file and is intentionally excluded from the release commit.

## Evidence

- Cross-family gates: `exp_opt/exp_opt166/results/gates166.json`, `exp_opt/exp_opt166/results/v1_0_manifest.json`
- Detailed release report: `exp_opt/exp_opt166/README.md`
- Per-family evidence: `exp_opt/exp_opt163/README.md` (NemoChonk), `exp_opt/exp_opt151/README.md` + `exp_opt/exp_opt164/README.md` (Cascade-3), `exp_opt/exp_opt138/README.md` + `exp_opt/exp_opt165/README.md` (Muse-Glimmer).
- **Tag status**: `v1.0.0` created and pushed after exp166 gates passed (100% gate pass).
