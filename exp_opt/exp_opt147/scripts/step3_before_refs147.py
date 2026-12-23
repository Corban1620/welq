"""exp147 Step 3: freeze pre-Strata reference prefill numbers into exp147 results for make_tables."""
from __future__ import annotations
import os, sys, json
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt147/scripts'))
import common147 as C


def main():
    out = C.RES / 'step3_before_refs147.jsonl'
    if out.exists(): out.unlink()
    for l in open(ROOT / 'exp_opt/exp_opt137/results/step2_b4prefill137.jsonl'):
        d = json.loads(l)
        if d.get('kind') == 'prefill137' and d.get('ckpt') == 'v127' and d.get('ctx') in (2048, 8192):
            C.append(out, dict(kind='qwen_prefill_before147', ctx=d['ctx'], tok_s=d['tok_s'],
                               source='exp137/step2_b4prefill137'))
    for l in open(ROOT / 'exp_opt/exp_opt145/results/step3_tiered_parity145.jsonl'):
        d = json.loads(l)
        if d.get('kind') == 'tiered_parity145' and d.get('ctx') == 32768 and d.get('variant') == '1.0:fp32':
            C.append(out, dict(kind='qwen_prefill_before147', ctx=32768, tok_s=d['prefill_tok_s'],
                               source='exp145/step3_tiered_parity145'))
    for l in open(ROOT / 'exp_opt/exp_opt132/results/step1_longctx132.jsonl'):
        d = json.loads(l)
        if d.get('kind') == 'step1_longctx132' and d.get('ckpt') == 'v127' and d.get('ctx') == 131072 and abs(float(d.get('depth', -1)) - 0.5) < 1e-6:
            C.append(out, dict(kind='qwen_prefill_before147', ctx=131072,
                               tok_s=round(131072.0 / d['prefill_s'], 2),
                               source='exp132/step1_longctx132'))
    for l in open(ROOT / 'exp_opt/exp_opt145/results/step5_ultralong145.jsonl'):
        d = json.loads(l)
        if d.get('kind') == 'ultralong145' and d.get('ctx') == 262144 and d.get('mode') == 'k0':
            C.append(out, dict(kind='qwen_prefill_before147', ctx=262144, tok_s=d['prefill_tok_s'],
                               source='exp145/step5_ultralong145'))
    for l in open(ROOT / 'exp_opt/exp_opt145/results/step2_lossless145.jsonl'):
        d = json.loads(l)
        if d.get('kind') == 'lossless_greedy145':
            C.append(out, dict(kind='dspine_before147', mode=d['mode'], match_tokens=d['match_tokens'],
                               total_tokens=d['total_tokens'], mean_draft_ms=d['mean_draft_ms'],
                               mean_tau=d['mean_tau']))
        if d.get('kind') == 'lossless_mc145':
            C.append(out, dict(kind='dspine_mc_before147', tv=d['tv'], fallbacks=d['fallbacks'], N=d['N']))
    for l in open(ROOT / 'exp_opt/exp_opt145/results/step1_pack.jsonl'):
        d = json.loads(l)
        if d.get('kind') == 'step1_pack':
            C.append(out, dict(kind='dspine_pack_before147', artifact_gib=d['artifact_gib'],
                               file_bytes=d['file_bytes'], packed_bpw=d['packed_bpw']))
    for l in open(ROOT / 'exp_opt/exp_opt145/results/step1_parity.jsonl'):
        d = json.loads(l)
        if d.get('kind') == 'step1_parity_dspine2':
            C.append(out, dict(kind='dspine_parity_before147', logit_cos_min=d['logit_cos_min'],
                               logit_cos_mean=d['logit_cos_mean'], exact_7tok_rows=d['exact_7tok_rows']))
    # exp145 multi-domain summary also frozen for before-vs-after table
    rows = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt145/results/step4_bench_md145.jsonl') if l.strip()]
    C.append(out, dict(kind='md_before147', n=len(rows), source='exp145/step4_bench_md145'))
    print('[before_refs147] done', flush=True)

if __name__ == '__main__':
    main()
