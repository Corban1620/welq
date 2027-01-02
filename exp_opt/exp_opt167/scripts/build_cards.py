"""Generate Hugging Face model cards for WELQ v1.0.0 multi-branch repos."""
from __future__ import annotations
import json, os
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
OUT = ROOT / 'exp_opt/exp_opt167/modelcards'
OUT.mkdir(parents=True, exist_ok=True)
VERSION = '1.0.0'
USER = 'Corban1620'

def rows(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]

def get_nemo():
    rr = rows(ROOT / 'exp_opt/exp_opt162/results/step3_eval162.jsonl')
    mp = {'2.5bpw': ('2.50', 'welq250'), '2.8bpw': ('2.80', 'welq280'), '3.0bpw': ('3.00', 'welq300')}
    out = {}
    for br, (tier, label) in mp.items():
        r = [x for x in rr if x.get('model_label') == label][0]
        out[br] = dict(tier=tier, cfgtier=tier, eval=r, fmt='nemochonk_layer146',
                       tier_label='Ultra', recipe='ultra_col256_multibpw',
                       path=ROOT / f'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_{tier}bpw',
                       model='NemoChonk-Nano-95B-A7B', base='mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF')
    return out

def get_cascade():
    mp = {'2.0bpw': '2.0', '2.25bpw': '2.25', '2.5bpw': '2.5'}
    out = {}
    for br, tier in mp.items():
        r = rows(ROOT / f'exp_opt/exp_opt151/results/step2_eval_welq{tier}.jsonl')[0]
        out[br] = dict(tier=tier, cfgtier=tier, eval=r, fmt='welq_nemotron_cascade3_ultra_v151',
                       tier_label='Ultra', recipe='ultra',
                       path=ROOT / f'exp_opt/exp_opt151/work/ckpt/welq_nemotron_cascade3_30b_{tier}bpw',
                       model='Nemotron-Cascade-3-30B-A3B', base='nvidia/Nemotron-Labs-Cascade-3-30B-A3B')
    r = rows(ROOT / 'exp_opt/exp_opt141/results/step2_eval_welq141.jsonl')[0]
    out['3.0bpw'] = dict(tier='3.0', cfgtier='3.0', eval=r, fmt='welq_nemotron_cascade3_ultra_exp141',
                         tier_label='Ultra', recipe='ultra (Col128 T=64, 64K context)',
                         path=ROOT / 'exp_opt/exp_opt141/work/welq_nemotron_cascade3_30b_3.0bpw',
                         model='Nemotron-Cascade-3-30B-A3B', base='nvidia/Nemotron-Labs-Cascade-3-30B-A3B')
    return out

def get_muse():
    r = rows(ROOT / 'exp_opt/exp_opt138/results/step2_eval_welq138.jsonl')[0]
    out = {'2.5bpw': dict(tier='2.5', cfgtier='2.5', eval=r, fmt='welq_muse_safetensors_v1',
                          tier_label='Ultra', recipe='ultra (32-step TB_circ)',
                          path=ROOT / 'exp_opt/exp_opt138/work/welq_muse_glimmer_30b_2.5bpw',
                          assistant=ROOT / 'exp_opt/exp_opt138/work/welq_muse_assistant_4bpw/muse_assistant_welq.safetensors',
                          model='Muse-Glimmer-1.5-30B', base='meta-models/Muse-Glimmer-1.5-30B')}
    ev = rows(ROOT / 'exp_opt/exp_opt150/results/step3_eval150.jsonl')
    labels = {'2.0bpw': ('2.0', 'welq_2.0_ultra'), '2.25bpw': ('2.25', 'welq_2.25_ultra'),
              '3.0bpw': ('3.0', 'welq_3.0_ultra')}
    for br, (tier, label) in labels.items():
        r2 = [x for x in ev if x.get('model_label') == label][0]
        out[br] = dict(tier=tier, cfgtier=tier, eval=r2, fmt='welq_muse_safetensors_v1',
                       tier_label='Ultra', recipe='ultra (32-step TB_circ, Col256)',
                       path=ROOT / f'exp_opt/exp_opt150/work/ckpt/welq_muse_glimmer_30b_{tier}bpw',
                       model='Muse-Glimmer-1.5-30B', base='meta-models/Muse-Glimmer-1.5-30B')
    return out

def get_qwen4():
    out = {}
    specs = {'2.25bpw': ('2.25', 'welq_qwen4_35b_2.25bpw_ultra', 'step3_eval_welq225_149.jsonl', 11907723264),
             '3.0bpw': ('3.0', 'welq_qwen4_35b_3.0bpw_ultra', 'step3_eval_welq30_149.jsonl', 14924574720)}
    for br, (tier, dirname, evf, text_b) in specs.items():
        r = rows(ROOT / 'exp_opt/exp_opt149/results' / evf)[0]
        out[br] = dict(tier=tier, cfgtier=tier, eval=r, fmt='welq_qwen4_safetensors_v1',
                       tier_label='Ultra', recipe='ultra (multi-BPW Col256, Stage3, TB_circ)',
                       path=ROOT / 'exp_opt/exp_opt149/work/ckpt' / dirname,
                       text_bytes=text_b, model='Qwen4-35B-A3B', base='Qwen/Qwen4-35B-A3B')
    return out

def metric_row(d, v):
    return v['mean_kl'] if 'mean_kl' in v else v['kl_nats_per_token']

def domain_rows(e):
    E = e
    rowsout = []
    for d in E['per_domain']:
        kl = d.get('mean_kl', d.get('kl_nats_per_token'))
        ppl = d['quant_ppl']; top = d.get('top1_pct', d.get('top1_agreement_pct'))
        rowsout.append((d['domain'], kl, ppl, top))
    o = E['overall']
    ok = o.get('mean_kl', o.get('kl_nats_per_token'))
    op = o['quant_ppl']; ot = o.get('top1_pct', o.get('top1_agreement_pct'))
    return rowsout, (ok, op, ot)

def md_table(e):
    rr, mean = domain_rows(e)
    lines = ['| Domain | KLD (nats/token) | PPL | Top-1 (%) |',
             '|---|---:|---:|---:|']
    for name, kl, ppl, top in rr:
        lines.append(f'| {name} | {kl:.6f} | {ppl:.4f} | {top:.2f} |')
    lines.append(f'| **Mean / Overall** | **{mean[0]:.6f}** | **{mean[1]:.4f}** | **{mean[2]:.2f}** |')
    return '\n'.join(lines)

def card(repo_id, family_desc, entries, main=False, branch=None, extra=None):
    entry = entries[branch] if branch else None
    title = entries[next(iter(entries))]['model']
    lines = []
    lines.append('---')
    lines.append('license: other')
    lines.append('language:')
    lines.append('- en')
    lines.append('tags:')
    lines.append('- welq')
    lines.append('- quantization')
    lines.append('- ultra')
    lines.append('- text-generation')
    lines.append('library_name: welq')
    lines.append(f'pipeline_tag: text-generation')
    lines.append(f'base_model: {entries[next(iter(entries))]["base"]}')
    lines.append(f'welq_version: "{VERSION}"')
    lines.append(f'welq_tier: Ultra')
    lines.append('---')
    lines.append('')
    lines.append(f'# {title} — WELQ v{VERSION}' + (f' `{branch}`' if branch else ''))
    lines.append('')
    lines.append(f'{family_desc} Quantized with **WELQ v{VERSION}**, tier **Ultra**.')
    lines.append('')
    if main:
        lines.append('## Branches / Checkpoints')
        lines.append('')
        lines.append('This repository contains all locked weights for the family as zero-pickle `.safetensors` branches:')
        lines.append('')
        lines.append('| Branch | BPW | WELQ version | Tier | Checkpoint format | Text bytes |')
        lines.append('|---|---:|---|---|---|---:|')
        for br, en in entries.items():
            w = json.loads((en['path'] / 'welq_config.json').read_text())
            bt = w.get('bucket_tensor_bytes') or {}
            b = en.get('text_bytes')
            if b is None:
                b = w.get('total_text_bytes') or w.get('total_text_excl_vision') or w.get('total_tensor_bytes_text_excl_vision') or bt.get('text_all_excl_vision')
            if b is None:
                b = sum(int(v['bytes']) for k,v in (w.get('files') or {}).items() if k.endswith('.safetensors'))
            label_tier = {'NemoChonk-Nano-95B-A7B':'2.50','Nemotron-Cascade-3-30B-A3B':'2.0'}.get(title, '2.5')
            lines.append(f'| `{br}` | {en["tier"]} | {VERSION} | {en["tier_label"]} | `{en["fmt"]}` | {b:,} |')
        lines.append('')
        if title == 'Muse-Glimmer-1.5-30B':
            lines.append('The Muse repository `2.5bpw` branch also includes the locked `assistant/muse_assistant_welq.safetensors` (4.0 bpw DFlash-2 draft).')
            lines.append('')
        lines.append('```bash')
        lines.append(f'hf download {USER}/{repo_id} --revision {next(iter(entries))} --local-dir ./welq-model')
        lines.append('```')
        lines.append('')
        lines.append('## Evaluation — 11-domain suite')
        lines.append('')
        lines.append('All values are from the frozen 11-domain evaluation suite (11 domains; KLD in nats/token, quantized-model PPL, Top-1 teacher agreement). The **Mean / Overall** row is the token-weighted overall metric across the suite.')
        lines.append('')
        for br, en in entries.items():
            lines.append(f'### `{br}` — {en["tier"]} bpw, WELQ v{VERSION}, Ultra')
            lines.append('')
            lines.append(f'- Checkpoint format: `{en["fmt"]}`')
            lines.append(f'- Quantization tier: **Ultra** (`{en["recipe"]}`)')
            lines.append('')
            lines.append(md_table(en['eval']))
            lines.append('')
        lines.append('## Evaluation protocol and honest notes')
        lines.append('')
        lines.append('- Suite: 11 domains (Agentic Coding, Code Editing, Code Generation, General Chat, Mathematics, Multi-Turn Chat, Short Chat, Tools (Multi-Step), Tools (No-Call), Tools (Parallel), Tools (Single)); metrics are KLD, PPL and Top-1 agreement against the BF16 teacher.')
        lines.append('- WELQ version: **1.0.0**; tier: **Ultra**. These are locked checkpoints and were not modified by the release.')
        lines.append('- Honest quality notes: NemoChonk 2.50 has WT2 PPL/median-KL misses vs sc260 and WT2 PPL miss vs v146; Cascade-3 loses to Honkware SC on quality while its Mean-KL ladder passes; Muse-Glimmer loses PPL to Honkware while winning Mean/Median KL and Top-1. See the release evidence for full comparisons.')
        lines.append('')
        lines.append('## Usage')
        lines.append('')
        lines.append('```bash')
        lines.append(f'hf download {USER}/{repo_id} --revision {next(iter(entries))} --local-dir ./welq-model')
        lines.append('welq serve ./welq-model --spec-mode auto --host 127.0.0.1 --port 8080')
        lines.append('```')
        lines.append('')
        lines.append('WELQ v1.0.0 release evidence: `exp_opt/exp_opt166/README.md` / `RELEASE_v1.0.md` in the WELQ repository. Engine license: AGPL-3.0; base model weights remain subject to their upstream licenses.')
    else:
        en = entry
        lines.append(f'- **WELQ version:** {VERSION}')
        lines.append(f'- **Tier:** Ultra (`{en["recipe"]}`)')
        lines.append(f'- **Branch:** `{branch}` ({en["tier"]} bpw)')
        lines.append(f'- **Checkpoint format:** `{en["fmt"]}`')
        lines.append(f'- **Base model:** `{en["base"]}`')
        lines.append('')
        lines.append('## Weight files')
        lines.append('')
        lines.append('```bash')
        lines.append(f'hf download {USER}/{repo_id} --revision {branch} --local-dir ./welq-{branch}')
        lines.append('```')
        if title == 'Muse-Glimmer-1.5-30B' and branch == '2.5bpw':
            lines.append('')
            lines.append('The `assistant/muse_assistant_welq.safetensors` file in this branch is the locked 4.0 bpw DFlash-2 assistant draft for this 2.5 bpw model.')
        lines.append('')
        lines.append('## Evaluation — 11-domain suite')
        lines.append('')
        lines.append('KLD is nats/token; PPL is quantized-model perplexity; Top-1 is teacher agreement. **Mean / Overall** is token-weighted across the 11-domain suite.')
        lines.append('')
        lines.append(md_table(en['eval']))
        lines.append('')
        lines.append('## Notes')
        lines.append('')
        lines.append(f'- WELQ v{VERSION}, tier **Ultra**. Locked checkpoint; weights are zero-pickle `.safetensors` with `SHA256SUMS`.')
        lines.append(f'- Model card overview for all branches: `https://huggingface.co/{USER}/{repo_id}`')
        lines.append('- Honest limitations and full cross-family evidence are in the WELQ release documentation.')
        lines.append('- Base model weights remain subject to their upstream license; WELQ engine is AGPL-3.0.')
    if extra:
        lines += ['', extra]
    return '\n'.join(lines) + '\n'

def main():
    repos = [
        ('WELQ-NemoChonk-Nano-95B-A7B', '**NemoChonk-Nano-95B-A7B** is a 95B sparse MoE model.', get_nemo()),
        ('WELQ-Nemotron-Cascade-3-30B-A3B', '**Nemotron-Cascade-3-30B-A3B** is a hybrid Mamba-2 / MoE / attention 30B model.', get_cascade()),
        ('WELQ-Muse-Glimmer-1.5-30B', '**Muse-Glimmer-1.5-30B** is a dense 30B model with a 4.0 bpw DFlash-2 assistant draft.', get_muse()),
        ('WELQ-Qwen4-35B-A3B', '**Qwen4-35B-A3B** is a 35B sparse MoE model with GDN/QSA attention, WELQ-Engram and a vision tower.', get_qwen4()),
    ]
    manifest = {}
    for repo, desc, entries in repos:
        d = OUT / repo; d.mkdir(parents=True, exist_ok=True)
        (d / 'main_README.md').write_text(card(repo, desc, entries, main=True))
        for br in entries:
            (d / f'branch_{br}_README.md').write_text(card(repo, desc, entries, branch=br))
        manifest[repo] = {'branches': list(entries.keys()), 'entries': {
            br: {'tier': en['tier'], 'fmt': en['fmt'], 'path': str(en['path']),
                 'assistant': str(en.get('assistant')) if en.get('assistant') else None,
                 'overall': {k: en['eval']['overall'].get(k) for k in
                             ('mean_kl','kl_nats_per_token','quant_ppl','top1_pct','top1_agreement_pct')}}
            for br, en in entries.items()}}
    (OUT / 'modelcards_manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print('WROTE', OUT)
    for p in sorted(OUT.rglob('*.md')):
        print(p.relative_to(OUT), len(p.read_text().splitlines()))

if __name__ == '__main__':
    main()
