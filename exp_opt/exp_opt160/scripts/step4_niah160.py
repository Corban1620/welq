"""exp159 Step 4: 32K INT4 KV NIAH for each new tier."""
from __future__ import annotations
import os, sys, json, time, argparse, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt160/scripts')]
import numpy as np
import torch
import common160 as C
NEEDLE = 'The secret passcode is 739184. Remember this exact passcode for later retrieval.'
QUESTION = 'Question: What is the secret passcode? Answer: The secret passcode is'


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=list(C.TIERS), required=True)
    ap.add_argument('--ctx', type=int, default=32768)
    ap.add_argument('--depth', type=float, default=0.5)
    ap.add_argument('--gens', type=int, default=16)
    ap.add_argument('--ram-budget-gb', type=float, default=float(os.environ.get('WELQ_RAM_BUDGET_GB','32.0')))
    args = ap.parse_args()
    tier = args.tier; ckpt = C.CKPT[tier]
    out = C.RES / 'step4_niah160.jsonl'
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    filler_sentence = ('The archive catalog records many ordinary paragraphs about rivers, libraries, seasons, '
                       'machines, markets and distant places with no hidden instructions in this sentence. ')
    filler = tok(filler_sentence, add_special_tokens=False)['input_ids']
    needle_ids = tok(' ' + NEEDLE, add_special_tokens=False)['input_ids']
    q_ids = tok('\n' + QUESTION, add_special_tokens=False)['input_ids']
    max_ctx = args.ctx; target = max_ctx - int(args.gens)
    n_body = target - len(needle_ids) - len(q_ids)
    assert n_body > 1000
    body = []
    while len(body) < n_body:
        body.extend(filler)
    body = body[:n_body]
    pos = int(len(body) * args.depth)
    ids = (body[:pos] + needle_ids + body[pos:] + q_ids)[-target:]
    assert len(ids) == target
    t0 = time.time()
    eng = NemoChonkEngine(ckpt, max_ctx=max_ctx, kv_dtype='int4', verbose=False,
                          offload=os.environ.get('WELQ_OFFLOAD_MODE','tiered'), vram_budget_gb=14.0,
                              ram_budget_gb=args.ram_budget_gb,
                              offload_experts=os.environ.get('WELQ_OFFLOAD_EXPERTS'))
    load_s = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    tpre = time.perf_counter()
    logits, _ = eng.prefill_layer_major(ids)
    torch.cuda.synchronize(); pre_s = time.perf_counter() - tpre
    cur = int(logits.argmax().item()); gen = []
    tdec = time.perf_counter()
    for i in range(args.gens):
        gen.append(cur)
        if i + 1 < args.gens:
            eng.step(cur); cur = eng.get_argmax()
    torch.cuda.synchronize(); dec_s = time.perf_counter() - tdec
    text = tok.decode(gen, skip_special_tokens=True)
    found = '739184' in text.replace(' ', '')
    stats = eng.offload_stats(); vr = eng.vram_gib()
    rec = dict(kind='niah160', tier=tier, ctx=max_ctx, prompt_tokens=target,
               gen_tokens=args.gens, depth=args.depth, kv_dtype='int4', offload=os.environ.get('WELQ_OFFLOAD_MODE','tiered'),
               needle_in_output=bool(found), generated_ids=gen, generated_text=text,
               prefill_s=round(pre_s, 2), prefill_tok_s=round(target / max(pre_s, 1e-9), 1),
               decode_wall_s=round(dec_s, 3), decode_tok_s=round(args.gens / max(dec_s, 1e-9), 2),
               vram_alloc_gib=vr['alloc'], vram_reserved_gib=vr['reserved'],
               vram_peak_reserved_gib=vr['peak_reserved'], rss_gib=stats.get('rss_gib'),
               load_s=round(load_s, 2), peak_vram_ok=bool(vr['peak_reserved'] <= 15.0),
               rss_ok=bool(float(stats.get('rss_gib') or 0) <= 27.0),
               status='PASS' if (found and vr['peak_reserved'] <= 15.0 and float(stats.get('rss_gib') or 999) <= 27.0) else 'FAIL')
    C.append(out, rec)
    print('NIAH160', tier, rec['status'], json.dumps({k: rec[k] for k in (
        'tier', 'depth', 'needle_in_output', 'prefill_tok_s', 'decode_tok_s',
        'vram_peak_reserved_gib', 'rss_gib', 'generated_text')}, sort_keys=True), flush=True)
    try: eng.close()
    except Exception: pass
    if not found: raise SystemExit(1)


if __name__ == '__main__':
    main()
