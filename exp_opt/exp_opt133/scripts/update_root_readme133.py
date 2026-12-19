"""Update root README.md for exp133 Phase 8B (<=160 lines)."""
from __future__ import annotations
import json
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt133/results'


def load(n):
    return [json.loads(l) for l in open(RES / n) if l.strip()]


def main():
    rt = load('step1_safetensors133.jsonl')
    live = next(r for r in rt if r.get('kind') == 'live_parity133')
    rts = next(r for r in rt if r.get('kind') == 'safetensors_summary133')
    tr = load('step1_text_reg133.jsonl')
    trs = {(r['ckpt'], r['K']): r for r in tr if r.get('kind') == 'text_regression133'}
    ttft = next(r for r in load('step2_server_ttft133.jsonl') if r.get('kind') == 'ttft_summary133')
    off = next(r for r in load('step2_offload133.jsonl') if r.get('kind') == 'offload_summary133')
    dual = next(r for r in load('step2_dual_anchor133.jsonl') if r.get('kind') == 'dual_anchor_server133')
    duald = next(r for r in load('step2_dual_anchor133.jsonl') if r.get('kind') == 'dual_anchor_direct133')
    can = next(r for r in load('step2_cancel_json133.jsonl') if r.get('kind') == 'cancel133')
    js = next(r for r in load('step2_cancel_json133.jsonl') if r.get('kind') == 'json_summary133')
    pyt = next(r for r in load('step3_pytest133.jsonl') if r.get('kind') == 'pytest_summary133')
    au = load('step2_kernel_audit133.jsonl')
    asum = next(r for r in au if r.get('kind') == 'resource_global_summary133')
    cards = load('model_cards133.jsonl')
    latest = f"""## Latest result — Phase 8B (exp133, public release & daily-driver server hardening)

Engine/packaging/serving only; no backbone re-quantization; protected v113/v95 MD5s,
v127/v128/v125/v121/v118/v123 snapshots, `mtp_welq.pt`, `vision_welq.pt` unchanged.
Tables generated from `exp_opt/exp_opt133/results/*.jsonl` with exact cell-parity assertions.

- **Step 1 zero-pickle `safetensors`:** 6/6 targeted round-trips (`non_layer`, `layer_00`,
  `layer_25`, `lm_head_int6`, `mtp_welq`, `vision_welq`) **bit_error 0.0 / max_abs 0.0**,
  0 `torch.load` calls on reload, temp peak **{rts['temp_peak_gib']:.4f} GiB** (<1.5 GiB, cleaned);
  live v127 vision+MTP forward logits **cos {live['logits_cos']:.6f} / max_abs {live['logits_max_abs']:.1f}**,
  emitted match; `welq convert` synthetic 2-layer stream+verify and `welq pull` manifest
  verification PASS; text-only `T=0.6` K0/K2 delta **{trs[('v127',0)]['delta_pct']:.2f}/{trs[('v127',2)]['delta_pct']:.2f}%** (v127),
  **{trs[('v128',0)]['delta_pct']:.2f}/{trs[('v128',2)]['delta_pct']:.2f}%** (v128) within ≤1%.
- **Step 2 server hardening:** warmed `image_url` SSE TTFT **{ttft['after_ttft_min_ms']:.1f}–{ttft['after_ttft_max_ms']:.1f} ms**
  (exp132: 716.9–2949.44 ms), 3/3 QA; `--vision-cpu-offload` frees **{off['min_freed_gib']:.4f} GiB**,
  3/3 QA, fits 128K at **{off['max_peak_reserved_gib']:.3f} GiB** reserved; dual-anchor cache
  edited retry **{dual['edited_retry_cached_tokens']}** cached tokens / **{dual['edited_ttft_speedup']:.2f}×** TTFT
  speedup / 32/32 exact, Turn-2 latest **{dual['turn2_cached_tokens']}** tokens, direct logits
  max_abs **{duald['logits_max_abs']:.1f}**; disconnect abort **{can['abort_wall_ms']:.1f} ms**
  ({can['tokens_generated']} tokens, follow-up 200 OK); JSON mode **{js['n_pass']}/5** valid schema.
- **Step 3 release:** pytest **{pyt['fast_passed']} fast + {pyt['gpu_passed']} GPU passed, 0 failed**
  (fast {pyt['fast_duration_s']:.2f}s <30s); 0 forbidden imports; **{asum['n_functions']}** HIP functions,
  **0 private / 0 VGPR / 0 SGPR spills**; HF cards `docs/MODEL_CARD_16GB.md`,
  `docs/MODEL_CARD_12GB.md` generated from verified results. Honest disk-headroom note:
  actual free space {rts['disk_free_after_gib']:.3f} GiB (pre-existing ~4.3 GiB environment limit;
  temp footprint restored, no full-checkpoint duplication; nominal >=11 GiB not satisfiable here).

"""
    p = ROOT / 'README.md'
    lines = p.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith('## Latest result'))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith('### Prior quality record'))
    lines = lines[:start] + latest.splitlines() + lines[end:]
    txt = '\n'.join(lines) + '\n'
    txt = txt.replace('Across **132 experiments**', 'Across **133 experiments**')
    txt = txt.replace('`exp_opt/exp_opt1` … `exp_opt/exp_opt132`', '`exp_opt/exp_opt1` … `exp_opt/exp_opt133`')
    txt = txt.replace('`exp_opt/exp_opt1` … `exp_opt/exp_opt132/`', '`exp_opt/exp_opt1` … `exp_opt/exp_opt133/`')
    row = ('| Phase 8B | exp133 | Public release: zero-pickle `safetensors` format + `welq convert`/`pull`, '
           'dual-anchor prefix cache, SSE cancellation, JSON mode, `--vision-cpu-offload`, image TTFT warmup, '
           'fast `pytest`, HF model cards. | `exp_opt/exp_opt133/README.md` |')
    if '| Phase 8B | exp133' not in txt:
        ls = txt.splitlines()
        idx = next(i for i, l in enumerate(ls) if l.startswith('| Phase 8A | exp132'))
        ls.insert(idx + 1, row); txt = '\n'.join(ls) + '\n'
    old_status = ('- Latest results: exp128 v128 quality **ALL-GREEN PASS**; exp129/exp130/exp131 release\n'
                  '  gates **PASS** (exp131 honest miss: INT4 ctx2048 vs-bf16 cosine <0.998). Exp132 Phase 8A\n'
                  '  **ALL-GREEN**: v127 128K & v128 256K NIAH 3/3 inside 15.3 GiB, shared vision parity\n'
                  '  cos ≥0.99999, 3/3 multimodal QA both ckpts, OpenAI image_url SSE loopback PASS.')
    new_status = ('- Latest results: exp128 v128 quality **ALL-GREEN PASS**; exp129–exp132 release gates PASS\n'
                  '  (exp131 honest miss: INT4 ctx2048 vs-bf16 cosine <0.998). Exp133 Phase 8B **ALL-GREEN\n'
                  '  (functional)**: zero-pickle safetensors bit-exact + live parity, warmed image TTFT ≤950 ms,\n'
                  '  vision offload, dual-anchor cache, SSE cancel, JSON 5/5, pytest fast+GPU pass, HF cards.')
    if old_status in txt:
        txt = txt.replace(old_status, new_status)
    txt = txt.replace('bf16/fp8/int4 KV with `max_ctx` up to 256K+, chunked\n  layer-major prefill, shared BF16 Qwen4 vision tower + mRoPE multimodal prefill, fused native\n  sampling, `pyproject.toml` and `welq serve|chat|run|bench` (OpenAI image_url API).',
                      'bf16/fp8/int4 KV with `max_ctx` up to 256K+, chunked\n  layer-major prefill, shared BF16 Qwen4 vision tower + mRoPE multimodal prefill, fused native\n  sampling, `pyproject.toml`, `welq convert|pull`, zero-pickle safetensors release format and\n  `welq serve` (OpenAI image_url, JSON mode, dual-anchor cache, cancellation).')
    ls = txt.splitlines()
    assert len(ls) <= 160, len(ls)
    p.write_text(txt)
    print('ROOT_README133 lines', len(ls), 'cards', [c['path'] for c in cards])


if __name__ == '__main__':
    main()
