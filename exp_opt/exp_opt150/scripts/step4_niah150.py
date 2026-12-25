"""exp150 Step 4: 64K INT4 KV NIAH exactness + peak VRAM <=14.8 GiB on all 3 tiers."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import torch
import common150 as C
from welq.engine.muse_engine import MuseEngine

SPECS = {'2.0': ('20', C.CKPT_20), '2.25': ('225', C.CKPT_225), '3.0': ('30', C.CKPT_30)}
PASSKEY = '482917'
FILLER = ("In the quiet archive room the clerk records every ledger entry carefully, compares the totals twice, "
          "and returns the heavy cabinet key to its locked drawer before closing the shutter for the night. ")


def build_niah_ids(tok, ctx):
    # chat-template prefix/suffix with empty user content
    txt0 = C.render_muse(tok, [{'role': 'user', 'content': ''}], add_generation_prompt=True, reasoning_effort='low')
    ids0 = [int(x) for x in tok(txt0, add_special_tokens=False)['input_ids']]
    im = max(i for i, x in enumerate(ids0) if x == 200023)  # user <|message|>
    ie = ids0.index(200008, im)  # user <|eot|>
    prefix = ids0[:im + 1]; suffix = ids0[ie:]
    filler = [int(x) for x in tok(FILLER, add_special_tokens=False)['input_ids']]
    pk = [int(x) for x in tok(f' The secret passkey is {PASSKEY}. Remember this number.', add_special_tokens=False)['input_ids']]
    q = [int(x) for x in tok('\nQuestion: What is the secret passkey? Answer with only the six digits: ', add_special_tokens=False)['input_ids']]
    fill_len = ctx - len(prefix) - len(suffix) - len(pk) - len(q)
    assert fill_len > 1000, fill_len
    reps = fill_len // len(filler) + 2
    fill = (filler * reps)[:fill_len]
    d = max(1, int((ctx // 2) - len(prefix)))
    d = min(d, fill_len)
    ids = prefix + fill[:d] + pk + fill[d:] + q + suffix
    assert len(ids) == ctx, (len(ids), ctx)
    return ids


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=['2.0', '2.25', '3.0', 'all'], default='all')
    ap.add_argument('--ctx', type=int, default=65536)
    ap.add_argument('--gen', type=int, default=128)
    args = ap.parse_args()
    out = C.RES / 'step4_niah150.jsonl'
    if args.tier == 'all' and out.exists(): out.unlink()
    tiers = ['2.0', '2.25', '3.0'] if args.tier == 'all' else [args.tier]
    tok = C.load_tok()
    ids = build_niah_ids(tok, args.ctx)
    for tier in tiers:
        tag, ckpt = SPECS[tier]
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        eng = MuseEngine(str(ckpt), max_ctx=args.ctx + 256, kv_dtype='int4', verbose=False,
                         build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD),
                         embed_host=True, capture_taps=False, mr_build_dir=str(C.MR_BUILD),
                         viterbi_build_dir=str(C.VBUILD), wmma_build_dir=str(C.WH))
        load_s = time.time() - t0
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        tpre = time.perf_counter()
        logits_last, _ = eng.prefill_layer_major(ids, capture_taps=False)
        torch.cuda.synchronize()
        pre_s = time.perf_counter() - tpre
        peak_pre_alloc = torch.cuda.max_memory_allocated() / 2**30
        peak_pre_res = torch.cuda.max_memory_reserved() / 2**30
        # greedy decode using prefill logits then graph
        toks = []
        cur = int(logits_last.argmax().item())
        tgen = time.perf_counter()
        for i in range(args.gen):
            toks.append(cur)
            if i + 1 < args.gen:
                eng.pre_step(cur); eng.graph.replay()
                cur = int(eng.get_argmax())
        torch.cuda.synchronize()
        gen_s = time.perf_counter() - tgen
        peak_alloc = torch.cuda.max_memory_allocated() / 2**30
        peak_res = torch.cuda.max_memory_reserved() / 2**30
        text = tok.decode(toks, skip_special_tokens=False)
        exact = PASSKEY in text
        rec = dict(kind='niah150', tier=tier, ckpt=str(ckpt), ctx=args.ctx, kv_dtype='int4',
                   depth=0.5, passkey=PASSKEY, niah_exact=bool(exact), answer=text[:300],
                   load_s=round(load_s, 2), prefill_s=round(pre_s, 3),
                   prefill_tok_s=round(args.ctx / max(pre_s, 1e-9), 2),
                   gen_tokens=len(toks), gen_s=round(gen_s, 3),
                   peak_alloc_prefill_gib=round(peak_pre_alloc, 4),
                   peak_reserved_prefill_gib=round(peak_pre_res, 4),
                   peak_alloc_gib=round(peak_alloc, 4), peak_reserved_gib=round(peak_res, 4),
                   pass_vram_14_8=bool(peak_alloc <= 14.8 and peak_res <= 14.8),
                   pass_all=bool(exact and peak_alloc <= 14.8 and peak_res <= 14.8),
                   wall_s=round(time.time() - t0, 1))
        C.append(out, rec)
        print('[niah150]', json.dumps({k: rec[k] for k in ('tier', 'ctx', 'niah_exact',
              'peak_alloc_gib', 'peak_reserved_gib', 'prefill_tok_s', 'pass_all')}, sort_keys=True), flush=True)
        del eng, logits_last, toks
        gc.collect(); torch.cuda.empty_cache()
    # fail if any requested tier not pass
    latest = [r for r in C.rows(out) if r.get('kind') == 'niah150' and r['tier'] in tiers]
    if not all(r['pass_all'] for r in latest):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
