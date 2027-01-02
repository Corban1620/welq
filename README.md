# WELQ v1.0.0

Native gfx1201 inference engine, CLI and OpenAI-compatible server for strictly-packed, zero-pickle WELQ checkpoints on a 16 GB RX 9070 XT. v1.0.0 unifies three locked model families behind one shared speculation core, one zero-config CLI, and one server `/health` contract; exp168 adds Sage-A1.5 35B-A3B (host-embedding engine, MTP KV prefix prefill, elastic Qwen3-VL vision, grammar and SSE serving).

## Why WELQ

- **Four families, one surface**: NemoChonk-Nano-95B (sparse MoE), Nemotron-Cascade-3-30B-A3B (hybrid Mamba-2/MoE/attention), Muse-Glimmer-1.5-30B (dense), and Sage-A1.5-35B-A3B (Qwen3.5-MoE + GDN/GQA) all auto-detect from checkpoint metadata.
- **Shared speculation core `welq/spec/`**: universal exact-anchor Lookup (strong>=6 ladder, short/fuzzy caps, confirmation/cooldown/fail/efficiency guards, rolling break-even M=1 guard) + one raw-post-DFlash-headroom `spec_mode` resolver (`auto|dflash|lookup|off`). `auto` routes to `lookup` when raw <1.0 GiB, else `dflash`; Cascade-3 has no DFlash drafter so `auto`/`dflash` resolve to lossless Lookup; Sage-A1.5 adds lossless MTP+Lookup `auto|mtp|lookup|off`.
- **Zero-pickle runtime**: safetensors checkpoints and strict byte ceilings; production `welq/` has zero `torch.load`/`torch.save` calls and zero pickled artifacts in the release.
- **Native gfx1201 kernels**: Col256/Col128 trellis, WMMA MR attention (v2 SWA-ring-safe), staged M=16 early exit, single-launch graph decode, 2-stream compute/copy discipline, 0 HIP spills (exp168 Sage+Qwen4 audit: 455 functions; all release families spill-free).
- **Reproducible evidence**: every release claim is regenerated from `results/*.jsonl`, with honest misses kept visible.
- **exp168 Sage-A1.5 release**: 2.25 / 3.00 bpw WELQ checkpoints under Q2_K / Q3_K_S text-byte ceilings (12,626,705,224 B / 15,394,883,283 B), host-embedding engine (3.00 base 13.69 GiB), MTP KV prefix prefill, lossless MTP+Lookup `auto|mtp|lookup|off`, fast T=1.0 GPU sampling, elastic 27-layer Qwen3-VL vision, llguidance JSON grammar, strict Verification Mode, XML `spawn_subagent` tools and live SSE server. Details: [`exp_opt/exp_opt168/README.md`](exp_opt/exp_opt168/README.md).
- **exp167 runtime upgrades (checkpoint-compatible)**: RDNA4 16K prefill (NemoChonk +186–255% vs Step0 legacy; Qwen4 +28%/+67%), elastic GPU vision (0 MiB idle, exact BF16 features), GPU shortlist sampling for T=1.0 (single scalar readback, MC TV <=0.0088, 128/128 greedy parity), and optional `llguidance` JSON/tool grammar with lossless Lookup/DFlash speculation. Details: [`exp_opt/exp_opt167/README.md`](exp_opt/exp_opt167/README.md).

## Quickstart (30 seconds)

```bash
pip install -e .
welq --version                    # welq 1.0.0
CKPT=exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw
welq info "$CKPT"                 # metadata, bytes/ceilings, rates, SHA256SUMS
welq run "$CKPT" --offload tiered --vram-budget-gb 14 --ram-budget-gb 32 \
  --spec-mode auto --max-tokens 64 --prompt "Explain why the sky is blue."
welq serve "$CKPT" --offload tiered --vram-budget-gb 14 --ram-budget-gb 32 \
  --spec-mode auto --host 127.0.0.1 --port 8080 --max-ctx 32768
```

Positional `<ckpt>` works for `run|bench|chat|serve`; family flags are not required. `--spec-mode auto` computes raw = `max(0, budget - reserved - safety - dflash_footprint)` and chooses `lookup` iff raw < 1.0 GiB, else `dflash`.

```bash
curl http://127.0.0.1:8080/health   # family, version, requested/resolved spec, raw headroom, lookup stats
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"stream":true,"max_tokens":64}'
```

## Family quickstarts

```bash
# NemoChonk 95B (tiered host offload required on 16 GB)
welq bench exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw \
  --offload tiered --vram-budget-gb 14 --ram-budget-gb 32 --spec-mode lookup --max-tokens 32

# Cascade-3 30B hybrid (auto -> lossless Lookup fast-verify)
welq run exp_opt/exp_opt151/work/ckpt/welq_nemotron_cascade3_30b_2.0bpw \
  --spec-mode auto --max-ctx 8192 --max-tokens 32 --prompt "Hello"

# Muse-Glimmer 30B dense (auto -> DFlash on 16 GB; Lookup stays armed)
welq serve exp_opt/exp_opt138/work/welq_muse_glimmer_30b_2.5bpw \
  --spec-mode auto --host 127.0.0.1 --port 8081 --max-ctx 4096

# Sage-A1.5 35B-A3B (2.25 / 3.00 bpw; auto -> lossless MTP+Lookup)
welq serve exp_opt/exp_opt168/work/ckpt/welq_sage_a15_35b_3.00bpw --spec-mode auto --host 127.0.0.1 --port 8082 --max-ctx 4096 --vision
```

## Locked v1.0.0 families

| Family | Locked checkpoint(s) | Bytes / ceiling | Release quality | Engine headline |
|---|---|---:|---|---|
| **NemoChonk-Nano-95B** | exp162 `2.50 / 2.80 / 3.00` bpw + exp153 DFlash-2 | 31.00/34.38/36.84 GB <= exact ceilings | 11d Mean KL 0.0129/0.0080/0.0059; Top-1 97.01/97.55/97.93%; **HONEST PARTIAL** (WT2 misses) | K0 82.3/78.0/78.9, 71.4/67.9/70.4, 68.5/65.1/67.2 tok/s; auto 128/128 lossless; spec peak <=14.80 GiB |
| **Cascade-3-30B-A3B** | exp151 `2.0 / 2.25 / 2.5` bpw | 8.92/9.92/10.92 GB <= exact ceilings | Mean KL 0.0923/0.0790/0.0683; strict ladder PASS; **HONEST FAIL** vs Honkware SC | K0 ~130/128/125 tok/s; strict `pos>16384` ns64 gate parity 0.0; lossless Lookup 128/128 |
| **Muse-Glimmer-1.5-30B** | exp138 `2.5` bpw + `4.0` bpw assistant | 11,577,705,728 <= 11,578,571,140 B | Mean KL 0.0919 < Honkware 0.1032; Top-1 92.72%; **HONEST FAIL** on PPL | T=1 real-prompt auto 56.4 req/58.5 emit vs K0 41.8; copy T0 158.5/165.9, T1 110.6/114.1; SWA-ring v2 lossless |
| **Sage-A1.5-35B-A3B** | exp168 `2.25 / 3.00` bpw + MTP + 27-layer vision | 12,626,705,224 / 15,394,883,283 B text (< Q2_K / Q3_K_S) | 11d Mean KL 0.0243 / 0.0112, Top-1 95.81 / 97.28%; WT2 PPL 7.78 / 7.53 (beats Q2_K/Q3_K_S; see exp168 for EXL3/IQ3_S) | K0 108/107/99/91 & 107/105/98/89 tok/s @128/2K/8K/16K; auto 1.18-1.70x vs K0 all domains; peak 11.34 / 13.88 GiB |

Full per-tier quality/speed tables and audits: [`RELEASE_v1.0.md`](RELEASE_v1.0.md) and the family READMEs (`exp_opt168`, `exp_opt163`, `exp_opt151`, `exp_opt164`, `exp_opt138`, `exp_opt165`).

## Unified engine surface

- **Speculation**: `welq/spec/lookup.py` + `welq/spec/policy.py`; NemoChonk, Cascade-3 (`NemotronLookupSession`), Muse-Glimmer and Sage-A1.5 (lossless MTP + shared Lookup) use the shared core/policy. Cascade-3 has no DFlash drafter, so `auto`/`dflash` resolve to lossless Lookup.
- **Server schema**: `family`, `version`, `requested_spec_mode`, `resolved_spec_mode`, `raw_post_dflash_headroom_gib`, `lookup_enabled`, `dflash_loaded`, `lookup_stats` are reported by all four adapters (Sage-A1.5 included). Startup banners follow the same fields.
- **Offload audit**: strata-grade pinned-host/T1/T2/T3 offload paths audited; zero pickled runtime loaders; 2 persistent compute/copy streams per active engine; no `expandable_segments`.
- **v1.0.0 gates**: fresh cross-family parity/lossless, matched-suite auto no-regression, Cascade strict >16K graph gate, Muse SWA-wrap/MR16 staged parity, uniform live servers + zero-config CLI, 0 HIP spills, full pytest, protected assets, source audit, disk >=280 GiB. See [`exp_opt/exp_opt166/README.md`](exp_opt/exp_opt166/README.md) and `exp_opt/exp_opt166/results/v1_0_manifest.json`.

## Verification snapshot (exp166 fresh gates)

- **NemoChonk**: 128/128 lossless parity in auto/lookup/dflash all 3 tiers, graph-vs-eager 0.0; `auto` resolves lookup (raw <1.0 GiB), spec peak <=14.80 GiB, T3=0; K0 spot checks pass 75/65/65 tok/s floors and v146 88/78 floors; explicit 3.00 dflash >=150 tok/s.
- **Cascade-3**: strict >16K 64-split graph-vs-eager 0.0 at 128/2K/8K/16384/16385/32K all 3 tiers; lossless Lookup/auto 128/128; K0 regression >= exp151 marks; peak <=14.80 GiB.
- **Muse-Glimmer**: greedy 256/256 x5 modes, pos=2048 SWA-wrap 64/64 x5, MC TV <=0.00995, MR8/MR16 + staged M16 parity; real-prompt T1 auto beats K0 by >30%; 64K INT4 peak 8.998 GiB.
- **Unified surface**: live loopback `/health` schema identical all 4 families + SSE 200; zero-config CLI version/info/run/bench all families; 1,625 HIP funcs 0 spills (exp168 Sage+Qwen4 audit 455 0 spills); pytest pass; source audit zero torch.load/torch.save/forbidden imports; protected assets unchanged; free disk >=280 GiB.

## Release notes

- **exp168 (2027-01-02, no new tag)**: Sage-A1.5 35B-A3B (`qwen3_5_moe`, 40 layers) two zero-pickle WELQ tiers 2.25/3.00 bpw under Q2_K/Q3_K_S text ceilings (12,626,705,224 / 15,394,883,283 B + 893,175,624 B vision; MTP and 27-layer BF16 vision packed), 54/54 SHA256SUMS, bit_error 0, 10,240 expert pairs/tier, dual-val Stage3, frozen 11d+WT2 eval vs Q2_K/Q3_K_S/IQ3_S and EXL3 4.08 bpw, host-embed engine, MTP KV prefix prefill, lossless MTP+Lookup, fast T=1.0 GPU sampling, elastic vision, llguidance grammar, strict Verification Mode, XML `spawn_subagent` tools, live SSE server; 455 HIP funcs 0 spills. **HONEST PARTIAL**: WELQ 2.25 loses WT2 PPL vs larger IQ3_S (7.78 vs 7.62); WELQ 3.00 trails EXL3 4.08 on accuracy (11d PPL 2.0766 vs 2.0758, Top-1 97.28% vs 97.72%, higher KL) and is 3.54 GiB (3.81 GB) smaller than EXL3 full checkout (< ~5+ GiB target). Free disk 259.83 GiB; permanent ckpt dirs 13,519,885,535 / 16,288,063,594 B. See [`exp_opt/exp_opt168/README.md`](exp_opt/exp_opt168/README.md).
- **exp167 (2027-01-02, no new tag)**: RDNA4 runtime upgrades on locked v1.0.0 checkpoints — NemoChonk 16K 1873/1850/1470 tok/s (+251/+255/+186% vs Step0, peaks 14.67-14.78 GiB), Qwen4 16K +28%/+67% (cos 0.995/0.996, greedy 32/32); elastic GPU vision (0 MiB idle, 0.40-0.60 vs 3.23-3.38 GiB borrowed, BF16 cos 1.0); sampled T=1.0 fast shortlist + pair rejection (MC TV <=0.0088, 128/128 greedy, all spec peaks <=14.79 GiB; DFlash +12.6/+14.5/+12.4% vs before-K0; honest hardware-limit partial vs +12.7%); optional `llguidance` grammar (20/20 schema, 10/10 tool, mean speedup 1.15/1.14x, live SSE). Honest narrow misses: 2.80 K0 min 67.79 vs 68, 3.00 fresh 2K 1380 vs 1394, elastic speed ~2-3x cold reload (not 3.9x). 2,097 HIP funcs 0 spills, 182 passed/0 failed pytest. See [`exp_opt/exp_opt167/README.md`](exp_opt/exp_opt167/README.md).
- **v1.0.0 tag**: created and pushed after all exp166 cross-family release gates passed.
- **exp166 (this release)**: shared `welq/spec` unification, zero-config family auto-detection, zero-pickle torch.load removal, uniform server `/health`, unified manifest + `v1.0.0` release docs, full cross-family gate suite.
- **exp165**: Muse SWA-ring v2 attention fix, T=1 speculation recalibration, staged M=16; copy T=1 114.8 emit tok/s honest near-miss vs 115.
- **exp164**: Cascade-3 strict >16K 64-split gate + fast verify PASS; 2D-Hadamard/ReLU² quant repair rejected on quality and removed (honest partial).
- **exp163 / exp162**: NemoChonk raw-headroom auto policy, locked 3 tiers, release-ready CLI/server; quality remains locked HONEST PARTIAL.
- **exp151 / exp138**: Cascade-3 and Muse-Glimmer locked checkpoints and engine proofs.

## Honest limitations

- Quality is intentionally locked to the frozen checkpoints: NemoChonk has WT2 PPL/median misses (2.50) and WT2 PPL miss (3.00) while all 11-domain Mean/Median/Top-1 pass; Cascade-3 loses Honkware SC on quality though its ladder passes; Muse-Glimmer loses PPL while winning KL/Top-1.
- exp164 quant repair did not pass quality and its checkpoints were deleted; the full 5,888-expert 2D-Hadamard re-encode remains open. Only its Part A engine gate survives.
- Muse copy T=1 emitted throughput is 114.09 tok/s fresh (0.8% short of 115; exp165 114.8, either requested ~111), with DFlash draft ~14.4 ms and M16 verify ~62-64 ms; exp148 2K/8K high-tau numbers were partly SWA-ring corruption and are superseded.
- Auto is physical raw-headroom policy, not a workload quality/performance guarantee; canonical 16 GB NemoChonk raw ~0.90 GiB -> lookup, Muse raw 3.61 GiB -> dflash.
- Sage-A1.5 (exp168): WELQ 2.25 beats Q2_K and Q3_K_S on all reported metrics and beats IQ3_S on 11-domain Mean/Median KL and Top-1, but loses WT2 PPL (and WT2 mean KL) to the larger IQ3_S; WELQ 3.00 beats all three GGUFs but is 3.54 GiB smaller than EXL3 4.08 bpw, below the ~5+ GiB size-gap target. Prefill 340–440 tok/s is the main absolute throughput limitation; INT4 KV is approximate; EXL3 was scored with static tail-64-expert CPU split and item-level finite validation after the runtime's dynamic placement path produced NaN on this ROCm stack.
- `exp_opt/exp_opt101/scripts/quant101.py` remains an unrelated dirty file excluded from the release commit.

## Docs & layout

- `welq/` — production package (`spec/`, `engine/`, `kernels/`, `quant/`, `models/`, `eval/`, `io/`, `chat/`, `cli.py`, `server.py`); `RELEASE_v1.0.md` — multi-family release notes/requirements/limitations.
- `exp_opt/exp_opt168/` — Sage-A1.5 2.25/3.00 bpw WELQ checkpoints, quant/eval/engine/serving report and results. `exp_opt/exp_opt167/` — exp167 Strata v0.2.48 runtime-upgrade report/tables. `exp_opt/exp_opt166/` — v1.0.0 unification scripts/results/manifest/README. Prior phases: `exp_opt/exp_opt163/`, `exp_opt/exp_opt164/`, `exp_opt/exp_opt165/`, `exp_opt/exp_opt162/`, `exp_opt/exp_opt151/`, `exp_opt/exp_opt138/`; historical index in `docs/HISTORY.md`.
- `docs/` — model cards and historical tables. `tests/` — fast + GPU regression suite (`pytest -q tests/`).

## Hardware / ROCm requirements

- GPU: AMD Radeon RX 9070 XT / RDNA4 `gfx1201`, 16 GB VRAM.
- Host: 32 GB DDR5 (95B NemoChonk uses tiered pinned-host / T1-T2-T3 offload).
- Software: Python 3.14.10, PyTorch `2.15.0+rocm10.2.0`, HIP `7.17.26434`; Linux.
- No vendored engine edits; pinned contract `ba4019097d2b117145d1830500af6686980c48e5`.

## Server API quick reference

- `GET /health` — status, family, version, requested/resolved spec, raw headroom, lookup/dflash state, lookup stats, VRAM/offload layout where available.
- `GET /v1/models` — served model id(s).
- `POST /v1/chat/completions` — streaming SSE and non-streaming JSON; NemoChonk supports reasoning/tool-call parsing and parallel tool calls.
- `welq serve <ckpt>` accepts `--spec-mode auto|dflash|lookup|off` (Sage-A1.5: `auto|mtp|lookup|off`); explicit modes override auto. `WELQ_SPEC_AUTO_LOOKUP_HEADROOM_GIB` (or Muse `WELQ_MUSE_SPEC_AUTO_LOOKUP_HEADROOM_GIB`, Sage `WELQ_SAGE_SPEC_AUTO_LOOKUP_HEADROOM_GIB`) overrides the 1.0 GiB threshold.

## Changelog / evidence summary

- `exp_opt/exp_opt166/README.md` — unification design, before/after adapters, full cross-family gate tables, reproduce commands.
- `exp_opt/exp_opt166/results/v1_0_manifest.json` — authoritative asset manifest (all families, bytes/ceilings/slack/hashes).
- `RELEASE_v1.0.md` — release notes, quality/speed tables, quickstart, honest limitations.
- Historical per-phase tables live in `docs/HISTORY.md`; legacy `.pt` conversion is rejected in favour of safetensors.

## License

AGPL-3.0 — see `LICENSE`.
