"""exp146 Step 4: 32K INT4 NIAH PASS for NemoChonk engine."""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt146/scripts')]
import numpy as np, torch
import common146 as C

NEEDLE = 'The secret passcode is 739184. Remember this exact passcode for later retrieval.'
QUESTION = 'Question: What is the secret passcode? Answer: The secret passcode is'


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(C.RES / 'step4_niah146.jsonl'))
    ap.add_argument('--ctx', type=int, default=32768)
    ap.add_argument('--depth', type=float, default=0.5)
    ap.add_argument('--gens', type=int, default=16)
    args = ap.parse_args()
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(C.CKPT), trust_remote_code=True)
    filler_sentence = ('The archive catalog records many ordinary paragraphs about rivers, libraries, seasons, '
                       'machines, markets and distant places with no hidden instructions in this sentence. ')
    filler = tok(filler_sentence, add_special_tokens=False)['input_ids']
    needle_ids = tok(' ' + NEEDLE, add_special_tokens=False)['input_ids']
    q_ids = tok('\n' + QUESTION, add_special_tokens=False)['input_ids']
    max_ctx = args.ctx
    target = max_ctx - int(args.gens)  # leave room for generated tokens within 32K context
    # assemble filler until target - needle - q
    n_body = target - len(needle_ids) - len(q_ids)
    assert n_body > 1000
    body = []
    while len(body) < n_body:
        body.extend(filler)
    body = body[:n_body]
    pos = int(len(body) * args.depth)
    ids = body[:pos] + needle_ids + body[pos:] + q_ids
    ids = ids[-target:]
    assert len(ids) == target
    t0 = time.time()
    eng = NemoChonkEngine(C.CKPT, max_ctx=max_ctx, kv_dtype='int4', verbose=True,
                          offload='hybrid', vram_budget_gb=14.0)
    load_s = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    t_pre = time.time()
    logits, _ = eng.prefill_layer_major(ids)
    torch.cuda.synchronize()
    prefill_s = time.time() - t_pre
    cur = int(logits.argmax().item())
    gen = []
    t_dec = time.time()
    for i in range(args.gens):
        gen.append(cur)
        if i + 1 < args.gens:
            eng.step(cur); cur = eng.get_argmax()
    torch.cuda.synchronize()
    dec_s = time.time() - t_dec
    text = tok.decode(gen, skip_special_tokens=True)
    found = '739184' in text.replace(' ', '')
    stats = eng.offload_stats(); vr = eng.vram_gib()
    rec = dict(kind='niah146', ctx=max_ctx, prompt_tokens=target, gen_tokens=args.gens, depth=args.depth, kv_dtype='int4', offload='hybrid',
               needle_in_output=bool(found), generated_ids=gen, generated_text=text,
               prefill_s=round(prefill_s, 2), prefill_tok_s=round(target / max(prefill_s, 1e-9), 1),
               decode_wall_s=round(dec_s, 3), decode_tok_s=round(args.gens / max(dec_s, 1e-9), 2),
               vram_alloc_gib=vr['alloc'], vram_reserved_gib=vr['reserved'],
               vram_peak_reserved_gib=vr['peak_reserved'], rss_gib=stats.get('rss_gib'),
               load_s=round(load_s, 2), offload_stats=stats,
               status='PASS' if found else 'FAIL')
    C.append(Path(args.out), rec)
    print('NIAH146', rec['status'], json.dumps({k: rec[k] for k in ('ctx','depth','needle_in_output','prefill_tok_s','decode_tok_s','vram_peak_reserved_gib','rss_gib','generated_text')}, sort_keys=True), flush=True)
    eng.close()
    if not found: raise SystemExit(1)


if __name__ == '__main__':
    main()
