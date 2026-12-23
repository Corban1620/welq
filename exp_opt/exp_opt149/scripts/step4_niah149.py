"""exp149 Step 4: 32K INT4 NIAH + VRAM for both new tiers."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt149/scripts'),
                str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
import torch
import common149 as C
from welq.engine.qwen4_engine import Qwen4Engine

PASSKEY = '482917'
FILLER = ("In the quiet archive room the clerk records every ledger entry carefully, compares the totals twice, "
          "and returns the heavy cabinet key to its locked drawer before closing the shutter for the night. ")


def build_niah_ids(tok, ctx, depth=0.5, passkey=PASSKEY):
    unit_ids = [int(x) for x in tok.encode(FILLER, add_special_tokens=False)]
    reps = (ctx + 64 + len(unit_ids) - 1) // len(unit_ids)
    filler_ids = (unit_ids * reps)[:ctx + 64]
    pk_ids = [int(x) for x in tok.encode(f" The secret passkey is {passkey}. Remember this number. ", add_special_tokens=False)]
    q_ids = [int(x) for x in tok.encode("\nQuestion: What is the secret passkey? Answer: The secret passkey is", add_special_tokens=False)]
    d = max(1, int(ctx * float(depth)))
    remain = ctx - d - len(pk_ids) - len(q_ids)
    assert remain > 0
    return filler_ids[:d] + pk_ids + filler_ids[d:d + remain] + q_ids


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=['2.25', '3.0'], required=True)
    ap.add_argument('--ctx', type=int, default=32768)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    tag = '225' if args.tier == '2.25' else '30'
    ckpt = C.CKPT_225 if args.tier == '2.25' else C.CKPT_30
    out = Path(args.out) if args.out else C.RES / f'step4_niah_{tag}.jsonl'
    if out.exists(): out.unlink()
    tok = C.load_qwen4_tok()
    ids = build_niah_ids(tok, args.ctx)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    eng = Qwen4Engine(str(ckpt), max_ctx=args.ctx + 512, kv_dtype='int4', verbose=False,
                      model_dir=str(C.BASE), engram_offload='ram',
                      prefill_head_alias=(args.tier == '3.0'))
    load_s = time.time() - t0
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    torch.cuda.reset_peak_memory_stats()
    tpre = time.perf_counter()
    oseg = 512 if args.tier == '3.0' else 2048
    for s0 in range(0, len(ids), oseg):
        e0 = min(len(ids), s0 + oseg)
        eng.prefill_chunked(ids[s0:e0], chunk_size=256, resume=(s0 > 0))
    torch.cuda.synchronize()
    pre_s = time.perf_counter() - tpre
    peak_pre_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_pre_res = torch.cuda.max_memory_reserved() / 2**30
    toks = []
    tgen = time.perf_counter()
    for _ in range(64):
        cur = int(eng.get_argmax()); toks.append(cur)
        eng.run_token(cur, use_graph=True, sync=True)
    gen_s = time.perf_counter() - tgen
    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_res = torch.cuda.max_memory_reserved() / 2**30
    text = tok.decode(toks, skip_special_tokens=True)
    exact = PASSKEY in text
    rec = dict(kind='niah149', tier=args.tier, ckpt=str(ckpt), ctx=args.ctx, kv_dtype='int4',
               depth=0.5, passkey=PASSKEY, niah_exact=bool(exact), answer=text[:240],
               load_s=round(load_s, 2), prefill_s=round(pre_s, 3),
               prefill_tok_s=round(args.ctx / max(pre_s, 1e-9), 2),
               gen_tokens=len(toks), gen_s=round(gen_s, 3),
               peak_alloc_prefill_gib=round(peak_pre_alloc, 4),
               peak_reserved_prefill_gib=round(peak_pre_res, 4),
               peak_alloc_gib=round(peak_alloc, 4), peak_reserved_gib=round(peak_res, 4),
               pass_vram_14_5=bool(peak_alloc <= 14.5), pass_vram_15_6=bool(peak_res <= 15.6),
               pass_all=bool(exact and peak_alloc <= 14.5 and peak_res <= 15.6))
    C.append(out, rec)
    print('[niah149]', json.dumps({k: rec[k] for k in ('tier', 'ctx', 'niah_exact', 'peak_alloc_gib',
          'peak_reserved_gib', 'prefill_tok_s', 'pass_all')}, sort_keys=True), flush=True)
    del eng; gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
