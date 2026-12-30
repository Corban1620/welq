"""exp160 read-only diagnostic: locate 2.80 FP32 parity mismatch and log margin.

Saves exp_opt/exp_opt160/results/fp32_margin_280.json with (sample_idx, pos,
fp32_top1, engine_top1, fp32_logit_top1, fp32_logit_top2, fp32_margin, abs_diff)
for every mismatching greedy token on the canonical parity prompt.
"""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt160/scripts')]
import numpy as np
import torch
import common160 as C

PROMPTS = ['The capital of France is']


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', default='2.80')
    ap.add_argument('--tokens', type=int, default=64)
    ap.add_argument('--out', default=str(C.RES / 'fp32_margin_280.json'))
    args = ap.parse_args()
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from transformers import AutoTokenizer
    ckpt = C.CKPT[args.tier]
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    eng = NemoChonkEngine(ckpt, max_ctx=4096, kv_dtype='fp32', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0)
    all_recs = []
    for prompt in PROMPTS:
        ids = tok(prompt, add_special_tokens=False)['input_ids']
        gen = eng.generate_greedy(ids, n_tokens=args.tokens, use_graph=False)
        full = list(ids) + list(gen)
        eng_logits = eng.logits_for_ids(full)
        # release tiered GPU weights same as parity script
        if getattr(eng, 'offload', None) is not None:
            eng.offload.close(); eng.offload = None
        ctx = getattr(eng, '_tier_ctx', None)
        if ctx is not None:
            ctx['t1_bufs'] = []; ctx['t2_arena'] = None
            lw = ctx.get('layer_writer')
            if lw is not None: lw.t1_bufs = []
            ctx['layer_writer'] = None
        src = getattr(eng, '_source', None)
        if src is not None and hasattr(src, 't1_bufs'):
            src.t1_bufs = []; src._t1_base = []
        for lay in getattr(eng, 'layers', []):
            lay['dense'] = {}; lay['raw'] = {}; lay['exp'] = None
        eng._tier_ctx = None; eng._source = None
        gc.collect(); torch.cuda.empty_cache()
        ref_logits = eng.forward_fp32_reference(full)
        e_np = eng_logits.float().cpu().numpy(); r_np = ref_logits.float().cpu().numpy()
        for k in range(args.tokens):
            p = len(ids) - 1 + k
            a = e_np[p]; b = r_np[p]
            fp32_top1 = int(b.argmax()); eng_top1 = int(a.argmax())
            fp32_sorted = np.sort(b)[::-1]
            margin = float(fp32_sorted[0] - fp32_sorted[1])
            abs_diff = float(np.abs(a - b).max())
            if not (fp32_top1 == eng_top1 == int(gen[k])):
                all_recs.append(dict(
                    sample_idx=int(k), pos=int(p), prompt=prompt,
                    generated_token=int(gen[k]),
                    fp32_top1=fp32_top1, engine_top1=eng_top1,
                    fp32_logit_top1=float(fp32_sorted[0]),
                    fp32_logit_top2=float(fp32_sorted[1]),
                    fp32_margin=margin, abs_diff=abs_diff,
                    engine_logit_at_fp32_top1=float(a[fp32_top1]),
                ))
        # also record global min margin across all positions / max diff
        margins = []
        for k in range(args.tokens):
            p = len(ids) - 1 + k
            b = r_np[p]; s = np.sort(b)[::-1]
            margins.append(float(s[0] - s[1]))
        all_recs.append(dict(kind='summary', prompt=prompt, tokens=args.tokens,
                             mismatches=sum(1 for r in all_recs if 'sample_idx' in r and 'kind' not in r),
                             min_fp32_margin=min(margins),
                             min_margin_step=int(np.argmin(margins)),
                             max_abs_diff=float(np.abs(e_np - r_np).max())))
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(kind='fp32_margin_280', tier=args.tier, prompt=PROMPTS[0],
                   tokens=args.tokens, mismatches=[r for r in all_recs if 'sample_idx' in r],
                   summaries=[r for r in all_recs if r.get('kind') == 'summary'])
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    print('WROTE', out, json.dumps(payload, sort_keys=True)[:2000], flush=True)
    try: eng.close()
    except Exception: pass


if __name__ == '__main__':
    main()
