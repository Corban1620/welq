# WELQ v1.0.0

Native gfx1201 inference engine, CLI and OpenAI-compatible server for strictly-packed, zero-pickle WELQ checkpoints. v1.0.0 locks the NemoChonk-Nano-95B-A7B 2.50 / 2.80 / 3.00 bpw checkpoints from exp162 (unchanged, read-only) and replaces the bitrate-scaled `auto` speculation policy with raw post-DFlash VRAM headroom routing.

**Release gate verdict: PASS.** All Part C v1.0 engine/release gates PASS against the locked checkpoints; the exp162 quality table remains the documented HONEST PARTIAL (quality is not changed by v1.0). Release manifest: [`exp_opt/exp_opt163/results/v1_0_manifest.json`](exp_opt/exp_opt163/results/v1_0_manifest.json). Detailed evidence: [`exp_opt/exp_opt163/README.md`](exp_opt/exp_opt163/README.md).

## Highlights

- **Raw-headroom `--spec-mode auto`**: `raw = max(0, DYN_T1_BUDGET - reserved - safety - dflash_footprint)`; auto chooses zero-VRAM `lookup` when raw `< 1.0 GiB`, else explicit `dflash`. No bitrate scaling or tier names. Canonical 16 GB spec runtime raw headroom is **~0.90 GiB** on all three tiers -> `auto -> lookup`; telemetry reports `requested_spec_mode`, `resolved_spec_mode`, `raw_post_dflash_headroom_gib`, `lookup_enabled`, `dflash_loaded` consistently in `/health`, CLI banner/`spec:` JSON and benchmark rows.
- **Lossless speculation**: lookup + dflash + auto each **128/128** greedy parity on all 3 tiers; graph-vs-eager **0.0**; exact-FP32 parity **64/64** all 3 (min cos >=0.9999998).
- **Auto no-regression**: strict canonical and median T=1 auto >= K=0 on all 3 tiers; every condition Overall ratio >=0.995; spec peak **<=14.800 GiB** and T3=0; explicit 3.00 dflash canonical Code-Edit **>=150 tok/s** and peak <=14.800 GiB.
- **Core engine**: K=0 min `>75/65/65 tok/s`, 2K prefill `>1350 tok/s`, v146 regression K=0 `>=88@128 / >=78@8K`, 32K INT4 NIAH 3/3, RSS <=27 GiB.
- **Serving/CLI**: live loopback SSE all 3 tiers auto (multi-turn, reasoning/content split stream+non-stream, invalid effort HTTP 400, single + **parallel** tool calls with `role:tool` follow-up), explicit 3.00 dflash smoke, `/health`, `/v1/models`; `welq --version`, `welq info <ckpt>` (new), `welq run/bench` audited.
- **Integrity**: 1440 HIP functions 0 private/spills; full pytest 0 failed; protected 19/19 unchanged + exp153 DFlash + exp162 checkpoint SHA256SUMS verified; source audit 0 forbidden imports / 0 `torch.load` / 0 `.pt`; free disk >=280 GiB.

## Locked checkpoints

| Tier | Checkpoint directory | Text bytes | Exact ceiling B | Slack B | SHA256SUMS |
|---|---|---:|---:|---:|---|
| 2.50 | `exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw` | 31,002,134,974 | 31,002,202,991 | 68,017 | 51/51 verified |
| 2.80 | `exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.80bpw` | 34,383,792,574 | 34,383,875,730 | 83,156 | 51/51 verified |
| 3.00 | `exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_3.00bpw` | 36,839,033,278 | 36,839,048,866 | 15,588 | 51/51 verified |

Frozen references: `exp_opt/exp_opt146/work/welq_nemochonk_v146` (v146 checkpoint) and `exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8` (DFlash-2 INT8 drafter). exp163 does not modify, rebuild, or re-quantise any checkpoint.

## Quality (locked exp162; unchanged)

| Model | Text bytes | 11d Mean KL | 11d Med KL | Top-1 % | PPL | WT2 PPL | WT2 Med KL |
|---|---:|---:|---:|---:|---:|---:|---:|
| WELQ 2.50 | 31,002,134,974 | 0.012877 | 0.000575 | 97.010 | 1.8866 | 7.0750 | 0.022990 |
| WELQ 2.80 | 34,383,792,574 | 0.008016 | 0.000343 | 97.546 | 1.8865 | 6.9232 | 0.013698 |
| WELQ 3.00 | 36,839,033,278 | 0.005871 | 0.000261 | 97.933 | 1.8848 | 6.8546 | 0.010014 |
| v146 | 28,142,828,818 | 0.019670 | 0.001005 | 96.074 | 1.8969 | 7.0516 | 0.027255 |
| sc260 | 31,861,196,450 | 0.018263 | 0.000878 | 96.168 | 1.9050 | 6.9534 | 0.022185 |
| sc312 | 37,912,790,690 | 0.008986 | 0.000430 | 97.359 | 1.8860 | 6.8005 | 0.012268 |
| ab302 | 38,151,859,874 | 0.010683 | 0.000495 | 97.155 | 1.8970 | 6.8556 | 0.012415 |

**Honest quality limitations (locked exp162):** 2.50 loses WT2 PPL/median KL to sc260 (`7.0750` vs `6.9534`; `0.022990` vs `0.022185`) and WT2 PPL to v146 (`7.0516`); 3.00 loses WT2 PPL to sc312 (`6.8546` vs `6.8005`) while beating sc312 on all other metrics and all 11 domains and beating ab302 on every metric/domain. All 11-domain Mean/Median/Top-1 and byte ceilings pass; strict WT2 ladder fails only 2.50 WT2 PPL.

## v1.0 verification summary

| Tier | FP32 parity | Spec lookup/dflash/auto | Auto raw GiB | Auto strict O canonical / median T1 (K0) | Auto gate | Spec peak / explicit dflash peak | K0 128/2K/8K | Prefill 2K |
|---|---|---:|---:|---|---:|---|---:|---:|
| 2.50 | 64/64 cos 0.99999988 | 128/128 x3 | 0.8991 | 66.40 / 66.11 (61.49 / 60.60) | PASS | 14.7891 / 14.7891 GiB | 82.29/78.00/78.91 | 1756.5 |
| 2.80 | 64/64 cos 0.99999982 | 128/128 x3 | 0.8991 | 56.08 / 55.31 (52.62 / 51.75) | PASS | 14.7891 / 14.7891 GiB | 71.36/67.89/70.35 | 1687.1 |
| 3.00 | 64/64 cos 0.99999988 | 128/128 x3 | 0.8814 | 51.02 / 49.78 (49.17 / 48.75) | PASS | 14.7891 / 14.7891 GiB | 68.49/65.08/67.22 | 1393.0 |
| v146 | — | — | — | — | — | — | 92.78/89.09/88.17 | 1692.1 |

- Matched-suite auto gate PASS all 3; min condition ratio 1.0004 >=0.995; spec peak max 14.7891 <=14.800 GiB; T3=0 all rows.
- Explicit 3.00 `--spec-mode dflash`: canonical Code-Edit 155.76 tok/s >=150; peak 14.7891 GiB <=14.800.
- 32K INT4 NIAH ['PASS', 'PASS', 'PASS']; live SSE loopback 24 checks PASS; pytest 179 passed / 0 failed / 3 skipped; HIP 1440 functions 0 spills/private; protected 19/19 unchanged; free disk 288.6879 GiB.

## Quickstart

```bash
pip install -e .
CKPT=exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw
welq info "$CKPT"                      # new: metadata, bytes, rates, SHA256SUMS count, hashes
welq --version                         # welq 1.0.0

welq run --checkpoint "$CKPT" --offload tiered --vram-budget-gb 14 --ram-budget-gb 32 \
  --spec-mode auto --prompt "Explain why the sky is blue." --max-tokens 128
welq bench --checkpoint "$CKPT" --offload tiered --vram-budget-gb 14 --ram-budget-gb 32 \
  --spec-mode lookup --prompt "Hi" --max-tokens 32

welq serve --checkpoint "$CKPT" --offload tiered --vram-budget-gb 14 --ram-budget-gb 32 \
  --spec-mode auto --host 127.0.0.1 --port 8080 --max-ctx 32768
```

Speculation modes (NemoChonk v1.0): `--spec-mode auto` (raw post-DFlash VRAM headroom `<1.0 GiB` -> `lookup`, else `dflash`; threshold env `WELQ_SPEC_AUTO_LOOKUP_HEADROOM_GIB`), `dflash` (explicit frozen DFlash-2 + Lookup), `lookup` (zero-VRAM suffix lookup), `off` (target-only; `welq run` default is `off`, `welq serve` default is `auto`).

### OpenAI-compatible endpoints

```bash
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/health    # requested/resolved spec mode, raw headroom, T1/T2/T3 layout, bytes, VRAM
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "nemochonk-nano-95b-welq",
  "messages": [{"role": "user", "content": "Hello!"}],
  "stream": true, "temperature": 0, "max_tokens": 64}
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
resp = client.chat.completions.create(
    model="nemochonk-nano-95b-welq",
    messages=[{"role": "user", "content": "What is 2 + 2?"}],
    tools=[{"type": "function", "function": {"name": "get_weather", "description": "Weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
    temperature=0, max_tokens=128)
print(resp.choices[0].message)
```

## Hardware / software

- AMD Radeon RX 9070 XT, 16 GB, gfx1201 (RDNA4); 32 GB DDR5 host RAM; Python 3.14.10; torch 2.15.0+rocm10.2.0; HIP 7.17.26434.
- Engine patch contract remains pinned to the exp_opt1 vendor commit `ba4019097d2b117145d1830500af6686980c48e5`; no vendor edits.
- Record: `exp_opt/exp_opt163/results/v1_0_manifest.json` (checkpoint hashes/bytes/ceilings, frozen references, gates, measurements, docs hashes).

## Release status & honest limitations

- **Tag status**: **no `v1.0.0` git tag is created or pushed yet** — NemoChonk is release-ready (Part C gate pass = **true**), and `v1.0.0` tagging is pending the Cascade 3 and Glimmer engine passes.
- **Quality**: locked exp162 HONEST PARTIAL (see quality table/limitations above); v1.0 does not modify checkpoints or claim a new quality improvement.
- **Auto policy**: raw physical headroom only; on the canonical 16 GB speculative runtime it resolves `lookup` on all 3 tiers (~0.90 GiB < 1.0). Explicit `dflash` may use more VRAM (still <=14.800 GiB measured on 3.00) and is always available.
- **Matched-suite scope**: auto no-regression is verified on the matched 5-domain 128-token suite (`T=0`, canonical T=1, seeds 42/43/44), not a universal workload guarantee. 2K prefill uses the regular K=0 runtime defaults; speculative sessions use the 6.60 GiB T1 reserve / 14.80 GiB dynamic-T1 budget.
- **Release scope**: this closeout commits exp163 and the NemoChonk v1.0 release artifacts to `main`; tagging `v1.0.0` is deferred until Cascade 3 and Glimmer engine passes land.

See [`exp_opt/exp_opt163/README.md`](exp_opt/exp_opt163/README.md) for full tables and reproduction scripts.
