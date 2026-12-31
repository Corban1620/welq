# WELQ v1.0.0

Native gfx1201 inference engine, CLI and OpenAI-compatible server for strictly-packed, zero-pickle WELQ checkpoints on a 16 GB RX 9070 XT.

## Why WELQ

- **One 16 GB consumer GPU**: native HIP kernels for Col256/Col128 trellis decode, exact-FP32 parity, no CPU fallback in the hot path.
- **Packed & verified**: `bit_error == 0`, exact byte ceilings, zero-pickle `.safetensors`, `SHA256SUMS`, protected-asset checksums.
- **Full-stack**: single-launch graph decode, chunked prefill, tiered INT4 KV, MTP/DFlash/Lookup speculation, vision (Qwen4), OpenAI-compatible SSE.
- **Reproducible**: every table generated from `results/*.jsonl` with explicit gates; honest misses stay documented.

## v1.0.0 releases

- **Release notes**: [`RELEASE_v1.0.md`](RELEASE_v1.0.md) — raw-headroom `auto` routing, CLI/server polish, locked checkpoints, verification evidence, CLI/curl/OpenAI quickstart. NemoChonk is release-ready; `v1.0.0` tagging is pending the Cascade 3 and Glimmer engine passes.
- **Locked NemoChonk-Nano-95B-A7B checkpoints** (exp162, read-only): 2.50 / 2.80 / 3.00 bpw under `exp_opt/exp_opt162/work/ckpt/`; exact text bytes 31,002,134,974 / 34,383,792,574 / 36,839,033,278 (<= exact ceilings, SHA256SUMS verified).
- **Engine/CLI/server**: raw post-DFlash headroom `--spec-mode auto` (lookup when raw <1.0 GiB else dflash), consistent spec telemetry, new `welq info <ckpt> [--json]`, `welq --version` = 1.0.0, clean startup banner/health/models/chat endpoints.
- **Honest quality limitation (locked exp162)**: 2.50 loses WT2 PPL/median KL to sc260 and WT2 PPL to v146; 3.00 loses WT2 PPL to sc312 (`6.8546` vs `6.8005`) while winning all other metrics/domains vs sc312/ab302; all 11-domain Mean/Median/Top-1 and byte ceilings pass. Full table in `RELEASE_v1.0.md` / `exp_opt/exp_opt163/README.md`.
- **exp164 Cascade-3 repair (HONEST PARTIAL, checkpoint rejected/removed)**: strict `pos > 16384` ns64 gate + 16K faster ns32 branch + fast-verify 128/128 lossless/net speedup PASS; 2D zero-padding Hadamard kernels/quantizer parity + KL-weighted surgical spine rebuild under ceilings (`bit_error=0`) + ReLU² Stage-3 strict held-out KL guard (2.0 accepted -0.81% val KL; 2.25/2.5 reverted) run; quality loses exp151 on all 9 metrics/0-3 domains and 32K NIAH 0/3, so exp164 checkpoints were removed and exp151 retained. Full expert 2D re-encode remains open. Details in `exp_opt/exp_opt164/README.md`.
- **exp165 Glimmer engine pass (core PASS, 115 tok/s copy near-miss)**: fixed the MR attention SWA-ring wrap bug with v2 uncommitted-row WMMA attention (exact lossless at `pos>=2048`), added staged M=16 early-exit + Lookup exact-anchor ladder/break-even M=1 guard + raw-headroom `spec_mode`; T=1 real-prompt `auto` 56.5 req/58.6 emit vs K0 41.9 (+35%/+40%), copy T=0 164.7/172.4 tok/s, T=1 111.3/114.8 (emitted 0.17% short of 115, honest miss); greedy 256/256 x5, long-context 64/64 x5, MC TV<=0.00995, HIP 0 spills, pytest pass. Details in `exp_opt/exp_opt165/README.md`.

## Hero benchmark (v1.0 locked NemoChonk tiers, RX 9070 XT 16 GB, gfx1201)

| Tier | Text bytes <= ceiling | 11d Mean KL / Top-1 | Auto strict canonical O / median T1 O (K0) | Auto raw GiB | FP32 parity | K0 128/2K/8K tok/s | 2K prefill | Spec peak |
|---|---:|---|---|---:|---|---:|---:|---:|
| 2.50 | 31,002,134,974 <= 31,002,202,991 | 0.012877 / 97.010% | 66.40 / 66.11 (61.49 / 60.60) | 0.8991 -> lookup | 64/64 cos 0.99999988 | 82.29/78.00/78.91 | 1756.5 | 14.7891 GiB |
| 2.80 | 34,383,792,574 <= 34,383,875,730 | 0.008016 / 97.546% | 56.08 / 55.31 (52.62 / 51.75) | 0.8991 -> lookup | 64/64 cos 0.99999982 | 71.36/67.89/70.35 | 1687.1 | 14.7891 GiB |
| 3.00 | 36,839,033,278 <= 36,839,048,866 | 0.005871 / 97.933% | 51.02 / 49.78 (49.17 / 48.75) | 0.8814 -> lookup | 64/64 cos 0.99999988 | 68.49/65.08/67.22 | 1393.0 | 14.7891 GiB |

All Part C v1.0 engine/release gates **PASS** (quality remains the locked exp162 HONEST PARTIAL): lookup/dflash/auto 128/128 parity all 3, graph-eager 0.0, auto no-regression all 3, spec peak <=14.800 GiB/T3=0, explicit 3.00 dflash CE 155.76 >=150, K0 min >75/65/65, prefill >1350, v146 >=88/78, NIAH 3/3, live SSE 24 checks PASS, HIP 1440 funcs 0 spills, pytest 179 passed / 0 failed, protected 19/19 unchanged, free disk 288.6879 GiB.

## Quickstart (30 seconds)

```bash
pip install -e .
CKPT=exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw
welq info "$CKPT"
welq serve --checkpoint "$CKPT" --offload tiered --vram-budget-gb 14 --ram-budget-gb 32 \
  --spec-mode auto --host 127.0.0.1 --port 8080 --max-ctx 32768

curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"stream":true,"max_tokens":64}'
```

CLI use: `welq run --checkpoint <ckpt> --offload tiered --vram-budget-gb 14 --ram-budget-gb 32 --spec-mode auto --prompt "..."`; `welq bench ...` for warmed benchmarking. Speculation: `auto` (raw post-DFlash headroom <1.0 GiB -> lookup else dflash), `dflash`, `lookup`, `off`.

## v1.0 checks & audits

- Locked checkpoints SHA256SUMS verified 51/51 files per tier; frozen v146 and exp153 DFlash hashes unchanged; 19/19 protected assets unchanged.
- Engine: auto resolves lookup all 3 raw ~0.90-0.88 GiB; spec peak max 14.7891 GiB; K0 peak max 14.7988 GiB; RSS max 23.98 GiB; 32K INT4 NIAH 3/3.
- Serving: live loopback all 3 auto tiers (health/models/multi-turn/reasoning split/400 validation/single+parallel tools+role:tool) and explicit 3.00 dflash smoke all PASS; `/health` reports requested/resolved spec, raw headroom, T1/T2/T3 layout, tier bytes, peak budget.
- Audits: HIP 1440 functions 0 private/spills; source audit 129 py / 17 scripts, 0 forbidden imports, safe loader 0 `torch.load`, 0 `.pt`; pytest 179 passed / 0 failed / 3 skipped.
- Evidence: [`exp_opt/exp_opt163/README.md`](exp_opt/exp_opt163/README.md), [`exp_opt/exp_opt163/results/v1_0_manifest.json`](exp_opt/exp_opt163/results/v1_0_manifest.json), [`exp_opt/exp_opt162/README.md`](exp_opt/exp_opt162/README.md).

## Docs & layout

- `welq/` — production package: `engine/` (NemoChonk, Qwen4, Muse, Cascade, offload, lookup), `kernels/` HIP, `quant/`, `codebooks/`, `models/`, `eval/`, `cli.py`, `server.py`.
- `exp_opt/exp_opt163/` — v1.0 raw-auto policy, CLI/server packaging verification, scripts/results/README. `exp_opt/exp_opt164/` — strict >16K Cascade-3 engine gate, 2D Hadamard kernels, KL-weighted surgical rebuild, ReLU² Stage-3 KL guard; rejected checkpoints removed (honest partial). `exp_opt/exp_opt165/` — Glimmer T=1 speculation recalibration, lossless v2 MR attention, staged M=16, raw-headroom spec modes and audits. `exp_opt/exp_opt162/` — locked 3-tier checkpoints + quality. `exp_opt/exp_opt1`…`exp_opt161/` — prior experiments (`results/`, generated `README.md`).
- `docs/` — model cards (`MODEL_CARD_12GB.md`, `MODEL_CARD_16GB.md`), `HISTORY.md` (Phase 1–11A history + older tables). `tests/` — fast + GPU regression suite.

## Honest limitations

- **Quality is the locked exp162 HONEST PARTIAL** (not a v1.0 quality improvement): 2.50 WT2 PPL/median misses vs sc260/v146; 3.00 WT2 PPL miss vs sc312; strict WT2 ladder fails only 2.50 WT2 PPL. All 11-domain Mean/Median/Top-1 and byte ceilings pass.
- **Auto policy = raw physical VRAM headroom** (no bitrate/tier scaling): on the canonical 16 GB speculative runtime (6.60 GiB T1 reserve, 14.80 GiB dynamic-T1 budget, 64 MiB safety) raw ~0.90 GiB <1.0 -> lookup all 3. Explicit `--spec-mode dflash` bypasses auto. Matched-suite no-regression covers 5 domains x 128 tokens across T=0/T=1 seeds, not every workload.
- **v1.0.0 tag pending**: exp163 landed NemoChonk release readiness; exp164 delivered the Cascade-3 strict >16K engine repair (quant repair quality failed and was removed); exp165 delivered the Glimmer T=1 speculation/M=16 lossless engine pass (copy T=1 114.8 emit/tok/s vs 115 near miss). No `v1.0.0` tag yet; exp166 handles release unification/tagging.
- `--spec-mode auto` canonical runtime config differs from the K=0 long-prefill config (T1 reserve 7.30 GiB / dynamic budget 14.58 GiB). No checkpoint or quantisation changes in v1.0.

## License

AGPL-3.0 — see `LICENSE`.
