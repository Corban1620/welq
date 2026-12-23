"""exp146 Step 4: live --offload hybrid engine benchmark (ctx128/2048 decode >=25 tok/s, hit>=75%)."""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt146/scripts')]
import numpy as np, torch
import common146 as C


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(C.RES / 'step4_engine_bench146.jsonl'))
    ap.add_argument('--vram-budget-gb', type=float, default=14.0)
    ap.add_argument('--gen-tokens', type=int, default=128)
    args = ap.parse_args()
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(C.CKPT), trust_remote_code=True)
    t0 = time.time()
    eng = NemoChonkEngine(C.CKPT, max_ctx=4096, kv_dtype='bf16', verbose=True,
                          offload='hybrid', vram_budget_gb=args.vram_budget_gb)
    load_s = time.time() - t0
    base_text = ('The quick brown fox jumps over the lazy dog while a precise engineering benchmark '
                 'records every token latency across the long formatted prompt stream. ')
    base_ids = tok(base_text, add_special_tokens=False)['input_ids']
    while len(base_ids) < 4096:
        base_ids = base_ids + base_ids
    rows = []
    for ctx in (128, 2048):
        ids = base_ids[:ctx]
        torch.cuda.reset_peak_memory_stats()
        t_pre = time.time()
        logits, _ = eng.prefill_layer_major(ids)
        torch.cuda.synchronize()
        prefill_s = time.time() - t_pre
        cur = int(logits.argmax().item())
        # warmup 8 for ctx128 only (do not alter measured run)
        if ctx == 128:
            for _ in range(8):
                eng.step(cur); cur = eng.get_argmax()
            # reset and re-prefill so state is consistent with measured run
            logits, _ = eng.prefill_layer_major(ids)
            cur = int(logits.argmax().item())
        # measure generation
        st = time.time(); st_ev = torch.cuda.Event(enable_timing=True); en_ev = torch.cuda.Event(enable_timing=True)
        gen = []
        st_ev.record()
        for i in range(args.gen_tokens):
            gen.append(cur)
            eng.step(cur)
            cur = eng.get_argmax()
        en_ev.record(); torch.cuda.synchronize()
        wall = time.time() - st
        tok_s = args.gen_tokens / max(wall, 1e-9)
        stats = eng.offload_stats(); vr = eng.vram_gib()
        rec = dict(kind='engine_bench146', ctx=ctx, kv_dtype='bf16', offload='hybrid',
                   vram_budget_gb=args.vram_budget_gb, prompt_tokens=len(ids),
                   prefill_s=round(prefill_s, 3), prefill_tok_s=round(len(ids) / max(prefill_s, 1e-9), 1),
                   gen_tokens=args.gen_tokens, decode_wall_s=round(wall, 4),
                   tok_s=round(tok_s, 2), ms_per_tok=round(1000.0 / max(tok_s, 1e-9), 3),
                   vram_alloc_gib=vr['alloc'], vram_reserved_gib=vr['reserved'],
                   vram_peak_reserved_gib=vr['peak_reserved'],
                   rss_gib=stats.get('rss_gib'), offload_stats=stats,
                   load_s=round(load_s, 2), gen_sample=gen[:8])
        C.append(Path(args.out), rec); rows.append(rec)
        print('[bench146]', json.dumps({k: rec[k] for k in ('ctx', 'tok_s', 'ms_per_tok', 'vram_peak_reserved_gib', 'rss_gib')}, sort_keys=True),
              'hit', stats.get('adaptive_hit_pct'), flush=True)
    # 2K prefill measurement fresh
    ids = base_ids[:2048]
    eng.reset_state()
    torch.cuda.reset_peak_memory_stats()
    t_pre = time.time(); logits, _ = eng.prefill_layer_major(ids); torch.cuda.synchronize()
    prefill2k_s = time.time() - t_pre
    rec = dict(kind='engine_prefill2k146', tokens=2048, wall_s=round(prefill2k_s, 3),
               tok_s=round(2048 / max(prefill2k_s, 1e-9), 1), vram=eng.vram_gib(),
               offload_stats=eng.offload_stats())
    C.append(Path(args.out), rec); print('[bench146] prefill2k', rec['tok_s'], 'tok/s', flush=True)
    sm = dict(kind='engine_bench_summary146',
              rows=[dict(ctx=r['ctx'], tok_s=r['tok_s'],
                         adaptive_hit_pct=r['offload_stats'].get('adaptive_hit_pct', 0.0),
                         vram_peak_reserved_gib=r['vram_peak_reserved_gib'], rss_gib=r['rss_gib']) for r in rows],
              prefill2k_tok_s=rec['tok_s'], load_s=round(load_s, 2))
    C.append(Path(args.out), sm)
    eng.close()


if __name__ == '__main__':
    main()
