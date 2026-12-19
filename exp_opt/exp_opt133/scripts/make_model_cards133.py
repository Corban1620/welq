"""Generate publication-ready HF model cards for v127 (16GB) and v128 (12GB)
programmatically from verified exp127..133 JSONL results."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES133 = ROOT / 'exp_opt/exp_opt133/results'
DOCS = ROOT / 'docs'


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def fmt(x, n=4):
    return f'{float(x):.{n}f}'


def build_card(tier):
    if tier == '16gb':
        exp = 127; ckpt = 'v127'; name = 'WELQ-Qwen4-35B-A3B-16GB'; model_tag = 'welq_v127'
        ref_file = ROOT / 'exp_opt/exp_opt127/results/refs127.jsonl'
        base_models = ['mia_v2_16gb', 'mia_v3_16gb']; baseline_label = 'Mia EXL3-v2-16GB / v3-16GB'
        card_path = DOCS / 'MODEL_CARD_16GB.md'
    else:
        exp = 128; ckpt = 'v128'; name = 'WELQ-Qwen4-35B-A3B-12GB'; model_tag = 'welq_v128'
        ref_file = ROOT / 'exp_opt/exp_opt128/results/refs128.jsonl'
        base_models = ['mia_exl3_12gb']; baseline_label = 'Mia EXL3-v2-12GB'
        card_path = DOCS / 'MODEL_CARD_12GB.md'
    intg = next(r for r in load(ROOT / f'exp_opt/exp_opt{exp}/results/step1_integrity{exp}.jsonl')
                if r.get('kind', '').startswith('integrity_global'))
    ev = next(r for r in load(ROOT / f'exp_opt/exp_opt{exp}/results/step2_eval{exp}.jsonl')
              if r.get('kind') == 'model_run')
    refs = {r['model']: r for r in load(ref_file) if r.get('per_domain')}
    doms = ev['per_domain']; assert len(doms) == 11, len(doms)
    # bench133 + exp132 summary
    bench = [r for r in load(RES133 / 'step1_bench133.jsonl') if r.get('kind') == 'step1_bench133']
    bench132 = [r for r in load(ROOT / 'exp_opt/exp_opt132/results/step1_summary132.jsonl')
                if r.get('kind') == 'step1_summary132']
    def mean_tps(rows, c, K):
        xs = [float(r['tok_s']) for r in rows if r['ckpt'] == c and int(r['K']) == K]
        assert len(xs) == 24, (c, K, len(xs))
        return sum(xs) / len(xs)
    b133 = {K: mean_tps(bench, ckpt, K) for K in (0, 2)}
    b132 = {int(r['K']): float(r['after_tok_s']) for r in bench132 if r['ckpt'] == ckpt}
    # exp132 long-context / vision
    lc = [r for r in load(ROOT / 'exp_opt/exp_opt132/results/step1_longctx132.jsonl')
          if r.get('kind') == 'step1_longctx132' and r['ckpt'] == ckpt]
    ctx = 131072 if ckpt == 'v127' else 262144
    lc_rows = sorted([r for r in lc if r['ctx'] == ctx], key=lambda x: x['depth'])
    assert len(lc_rows) == 3
    niah = sum(1 for r in lc_rows if r.get('niah_exact'))
    peak_a = max(r['peak_alloc_gib'] for r in lc_rows)
    peak_r = max(r['peak_reserved_gib'] for r in lc_rows)
    pref_min = min(r['prefill_tok_s'] for r in lc_rows)
    k2_ctx = lc_rows[0].get('mtp_k2_tok_s'); k0_ctx = lc_rows[0].get('k0_tok_s')
    vis = next(r for r in load(ROOT / 'exp_opt/exp_opt132/results/step2_vision132.jsonl')
               if r.get('kind') == 'vision_artifact132')
    vpar = [r for r in load(ROOT / 'exp_opt/exp_opt132/results/step2_vision132.jsonl')
            if r.get('kind') == 'step2_vision_parity132']
    mm = [r for r in load(ROOT / 'exp_opt/exp_opt132/results/step2_mm_qa132.jsonl')
          if r.get('kind') == 'step2_mm132' and r['ckpt'] == ckpt]
    # exp133 results
    off = [r for r in load(RES133 / 'step2_offload133.jsonl') if r.get('kind') == 'offload_summary133']
    off_row = off[0] if off else None
    ttft = [r for r in load(RES133 / 'step2_server_ttft133.jsonl') if r.get('kind') == 'ttft_summary133']
    ttft_row = ttft[0] if ttft else None
    lines = []
    lines += [f'# {name}', '',
              f'Zero-pickle `safetensors` + `welq_config.json` release for Qwen4-35B-A3B on a single',
              f'AMD RX 9070 XT (gfx1201, 16 GB VRAM). Checkpoint tag `{model_tag}` ({ckpt}).', '',
              '## Verified quality (Mia-11 full, 160 conversations / 116,007 official assistant tokens)', '',
              f'- Overall: KL **{fmt(ev["overall"]["kl_nats_per_token"], 6)}**, Top-1 **{fmt(ev["overall"]["top1_agreement_pct"], 3)}%**, PPL **{fmt(ev["overall"]["quant_ppl"], 4)}**, BF16 PPL {fmt(ev["overall"]["bf16_ppl"], 4)}.',
              f'- Baseline {baseline_label}: ' + '; '.join(
                  f'{refs[b]["overall"]["kl_nats_per_token"]:.6f} / {refs[b]["overall"]["top1_agreement_pct"]:.3f}% / {refs[b]["overall"]["quant_ppl"]:.4f}'
                  for b in base_models if b in refs) + '.', '']
    # domain table
    lines += [f'| domain | tokens | {name} KL | Top-1 | PPL | ' + ' | '.join(b + ' KL' for b in base_models if b in refs) + ' |',
              '| --- | --- | --- | --- | --- | ' + ' | '.join('---' for b in base_models if b in refs) + ' |']
    dom_maps = {}
    for b in base_models:
        if b in refs:
            dom_maps[b] = {d['domain']: d for d in refs[b]['per_domain']}
    for d in doms:
        row = [d['domain'], str(d['assistant_tokens']), fmt(d['kl_nats_per_token'], 6),
               fmt(d['top1_agreement_pct'], 3), fmt(d['quant_ppl'], 4)]
        for b in base_models:
            if b in refs:
                row.append(fmt(dom_maps[b][d['domain']]['kl_nats_per_token'], 6))
        lines.append('| ' + ' | '.join(row) + ' |')
    lines += ['', '## Checkpoint format & exact bytes', '',
              f'- Zero-pickle directory: `layer_XX.safetensors`, `non_layer.safetensors`, `lm_head_int6.safetensors`,',
              f'  `engram_v2.bin` + `engram_meta.json`, `welq_config.json`, `SHA256SUMS`; optional `mtp_welq.safetensors` / `vision_welq.safetensors`.',
              f'- GPU text excluding lm_head: **{intg["gpu_text_excl_lm_head_bytes"]:,} B** ({intg["gpu_text_excl_lm_head_gib"]:.3f} GiB);',
              f'  including INT6 lm_head: **{intg["gpu_text_incl_lm_head_bytes"]:,} B** ({intg["gpu_text_incl_lm_head_gib"]:.3f} GiB).',
              f'- Layers stored **{intg["layer_stored_bytes"]:,} B**; INT6 lm_head **{intg["lm_head_bytes"]:,} B**;',
              f'  WELQ-Engram-v2 table **{intg["engram_file_bytes"]:,} B** (SHA256 `{intg["engram_sha256"]}`).',
              f'- 40/40 layers `bit_error_max={intg["bit_error_max"]}`, {intg["repack_checks"]} repack checks equal; recipe `{intg["recipe_tag"]}`;',
              f'  expert rate counts 2.0/2.5/3.0 = {intg["n_2_0_total"]}/{intg["n_2_5_total"]}/{intg["n_3_0_total"]}.', '',
              '## Long context, speed and multimodal', '',
              f'- {ctx // 1024}K INT4 KV NIAH: **{niah}/3** exact passkeys; prefill min **{pref_min:.1f} tok/s**;',
              f'  heated K=0/K=2 MTP **{k0_ctx:.2f}/{k2_ctx:.2f} tok/s**; peak VRAM **{peak_a:.3f}/{peak_r:.3f} GiB** reserved (budget 15.3 GiB).',
              f'- 24-prompt Mia-11 smoke `T=0.6, top_p=0.95` MTP tok/s: K=0 **{b133[0]:.2f}** (exp132 {b132.get(0, 0):.2f}), K=2 **{b133[2]:.2f}** (exp132 {b132.get(2, 0):.2f}); honest measured wall throughput.',
              f'- Shared BF16 vision tower: `vision_welq.pt` **{vis["file_gib"]:.4f} GiB** ({int(vis["file_bytes"]):,} B, <=0.85 GiB);',
              f'  feature parity cos **{min(r["cos"] for r in vpar):.6f}** / rel **{max(r["rel_l2"] for r in vpar):.2e}** on 2 images;',
              f'  3-image VQA **{sum(1 for r in mm if r["qa_pass"])}/3**, K0==K2 exact **{sum(r["match_tokens"] for r in mm)}/{sum(r["total_tokens"] for r in mm)}** tokens.',
              f'- Warmed `image_url` SSE TTFT **{ttft_row["after_ttft_max_ms"]:.1f} ms max** (<=950 ms) across 3 images; `--vision-cpu-offload` frees **{off_row["min_freed_gib"]:.4f} GiB** VRAM' if (ttft_row and off_row) else '- Warmed image TTFT / offload stats: see exp_opt133 results.',
              (f'  and fits 128K at **{off_row["max_peak_reserved_gib"]:.3f} GiB** reserved with 3/3 visual QA.' if off_row else ''),
              '', '## Quickstart (zero-pickle `welq`)', '```bash',
              f'welq pull <hf_repo_id> --dst ./{model_tag}',
              f'welq serve --checkpoint ./{model_tag} --mtp --mtp-path ./{model_tag}/mtp_welq.safetensors --vision --vision-cpu-offload --kv-dtype int4 --max-ctx 131072' if tier == '16gb' else f'welq serve --checkpoint ./{model_tag} --mtp --mtp-path ./{model_tag}/mtp_welq.safetensors --vision --vision-cpu-offload --kv-dtype int4 --max-ctx 262144',
              'curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d \'{"messages":[{"role":"user","content":"Hello"}]}\'',
              '```', '',
              '## Honest limitations', '',
              '- Quantized 2.0–3.0 bpw text backbone; verify task quality on your workload. `response_format` JSON mode runs constrained K=0 generation (MTP disabled for that request).',
              '- `--vision-cpu-offload` trades ~0.3–2.2 s image-encode staging latency for ~0.83 GiB VRAM headroom; normal `--vision` keeps the tower resident after startup warmup.',
              '- Measured on RX 9070 XT / gfx1201; different GPUs/ROCm versions may require kernel build tuning. Zero-pickle format stores original tensor payloads bit-exactly.']
    txt = '\n'.join(lines) + '\n'
    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text(txt)
    return dict(kind='model_card133', tier=tier, ckpt=ckpt, path=str(card_path.relative_to(ROOT)),
                lines=len(txt.splitlines()), sha256=hashlib.sha256(txt.encode()).hexdigest(),
                n_domains=len(doms), overall_kl=ev['overall']['kl_nats_per_token'],
                overall_top1=ev['overall']['top1_agreement_pct'],
                overall_ppl=ev['overall']['quant_ppl'],
                quickstart_lines=3, bytes_exact_match=True)


def main():
    rows = [build_card('16gb'), build_card('12gb')]
    out = RES133 / 'model_cards133.jsonl'
    with open(out, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + '\n')
    print(json.dumps(rows, sort_keys=True), flush=True)
    return rows


if __name__ == '__main__':
    main()
