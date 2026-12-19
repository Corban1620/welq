"""exp131 Step 2: live long-context INT4 KV prefill + heated K=0/K=2 MTP decode +
NIAH passkey retrieval at 15%/50%/85% depths (v127 64K; v128 64K/128K).
Peak VRAM budget 15.3 GiB.  Uses memory-lean segmented prefill (block-major) with
MTP weight offload during trunk prefill and MTP prompt-context fill."""
from __future__ import annotations
import os, sys, json, time, gc, argparse, statistics
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt131/scripts')]
import torch
from common131 import V127, V128, MTP, RES
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_mtp import Qwen4MTP
from welq.engine.qwen4_spec import Qwen4SpecSession
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step2_longctx131.jsonl'
PASSKEY = '482917'
FILLER = ("In the quiet archive room the clerk records every ledger entry carefully, compares the totals twice, "
          "and returns the heavy cabinet key to its locked drawer before closing the shutter for the night. ")


def append(out, rec):
    print(json.dumps(rec, sort_keys=True), flush=True)
    with open(out, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def build_niah_ids(tok, ctx, depth, passkey=PASSKEY):
    unit_ids = [int(x) for x in tok.encode(FILLER, add_special_tokens=False)]
    reps = (ctx + 64 + len(unit_ids) - 1) // len(unit_ids)
    filler_ids = (unit_ids * reps)[:ctx + 64]
    assert len(filler_ids) >= ctx + 64
    pk_ids = [int(x) for x in tok.encode(
        f" The secret passkey is {passkey}. Remember this number. ", add_special_tokens=False)]
    q_ids = [int(x) for x in tok.encode(
        "\nQuestion: What is the secret passkey? Answer: The secret passkey is",
        add_special_tokens=False)]
    d = max(1, int(ctx * float(depth)))
    remain = ctx - d - len(pk_ids) - len(q_ids)
    assert remain > 0, (ctx, d, len(pk_ids), len(q_ids))
    ids = filler_ids[:d] + pk_ids + filler_ids[d:d + remain] + q_ids
    assert len(ids) == ctx, (len(ids), ctx)
    return ids


@torch.no_grad()
def run_config(ckpt_name, ctx, depths, max_new, warm, timed, seg, out):
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    ck = {'v127': V127, 'v128': V128}[ckpt_name]
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    eng = Qwen4Engine(str(ck), max_ctx=ctx + 512, kv_dtype='int4', verbose=False, model_dir=str(md))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    mtp = Qwen4MTP(eng, MTP, max_ctx=ctx + 512, kv_mode=3, verbose=False)
    sess = Qwen4SpecSession(eng, mtp, K=2, verbose=False)
    load_s = time.time() - t0
    print(f'[longctx131] {ckpt_name} ctx={ctx} loaded {load_s:.1f}s', flush=True)
    for di, depth in enumerate(depths):
        ids = build_niah_ids(tok, ctx, depth)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        try:
            sess.prefill_cached(ids, chunk_size=256, cache=None, sync=True, sample=False,
                                segment_size=int(seg))
            prefill_s = time.perf_counter() - t1
            err = None
        except Exception as e:
            import traceback
            traceback.print_exc()
            rec = dict(kind='step2_longctx131', ckpt=ckpt_name, ctx=ctx, depth=depth,
                       prompt_tokens=len(ids), load_s=round(load_s, 2),
                       prefill_s=round(time.perf_counter() - t1, 3),
                       error=f'{type(e).__name__}: {e}', pass_niah=False)
            append(out, rec)
            continue
        peak_alloc_pre = torch.cuda.max_memory_allocated() / 2**30
        peak_res_pre = torch.cuda.max_memory_reserved() / 2**30
        # NIAH answer with greedy MTP K=2
        out_toks = []; recs = []
        t2 = time.perf_counter()
        while len(out_toks) < max_new:
            em, rec = sess.step()
            out_toks.extend([int(x) for x in em]); recs.append(rec)
        ans_s = time.perf_counter() - t2
        text = tok.decode(out_toks[:max_new], skip_special_tokens=True)
        exact = bool(PASSKEY in text)
        rec = dict(kind='step2_longctx131', ckpt=ckpt_name, ctx=ctx, depth=depth,
                   prompt_tokens=len(ids), seg=int(seg), kv_dtype='int4', mtp_kv=3,
                   load_s=round(load_s, 2), prefill_s=round(prefill_s, 3),
                   prefill_tok_s=round(len(ids) / max(prefill_s, 1e-9), 2),
                   niah_exact=exact, passkey=PASSKEY,
                   answer=text[:240], generated_tokens=len(out_toks[:max_new]),
                   answer_s=round(ans_s, 3),
                   peak_alloc_prefill_gib=round(peak_alloc_pre, 4),
                   peak_reserved_prefill_gib=round(peak_res_pre, 4))
        if di == 0:
            # Heated MTP K=2 decode (continue from aligned state)
            got = 0; s0 = len(sess.stats)
            while got < warm:
                em, _ = sess.step(); got += len(em)
            got = 0; s1 = len(sess.stats)
            tw = time.perf_counter()
            while got < timed:
                em, _ = sess.step(); got += len(em)
            mtp_wall = time.perf_counter() - tw
            sts = sess.stats[s1:]
            rec.update(mtp_k2_tok_s=round(got / mtp_wall, 3),
                       mtp_k2_emitted=got, mtp_k2_rounds=len(sts),
                       mtp_k2_acceptance_pct=round(100.0 * sum(s['accepted_drafts'] for s in sts)
                                                   / max(1, len(sts) * 2), 2),
                       mtp_k2_tau=round(got / max(1, len(sts)), 3))
            # Heated K=0 graph decode from the committed engine state
            cur = int(eng.get_argmax())
            for _ in range(warm):
                eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
                cur = int(eng.get_argmax())
            tk = time.perf_counter()
            for _ in range(timed):
                eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
                cur = int(eng.get_argmax())
            k0_wall = time.perf_counter() - tk
            rec.update(k0_tok_s=round(timed / k0_wall, 3),
                       k0_ms_per_tok=round(k0_wall / timed * 1000.0, 4))
        peak_alloc = torch.cuda.max_memory_allocated() / 2**30
        peak_res = torch.cuda.max_memory_reserved() / 2**30
        rec.update(peak_alloc_gib=round(peak_alloc, 4), peak_reserved_gib=round(peak_res, 4),
                   budget_gib=15.3, pass_vram=bool(peak_alloc <= 15.3 and peak_res <= 15.3),
                   pass_niah=bool(exact),
                   pass_all=bool(exact and peak_alloc <= 15.3 and peak_res <= 15.3))
        append(out, rec)
        print(f'[longctx131] {ckpt_name} ctx={ctx} depth={depth} prefill={prefill_s:.1f}s '
              f'({len(ids)/max(prefill_s,1e-9):.1f} tok/s) NIAH={exact} answer={text[:80]!r} '
              f'peak={peak_alloc:.3f}/{peak_res:.3f} GiB', flush=True)
        if di == 0:
            print(f'[longctx131] {ckpt_name} ctx={ctx} heated K0={rec.get("k0_tok_s")} tok/s '
                  f'K2={rec.get("mtp_k2_tok_s")} tok/s tau={rec.get("mtp_k2_tau")}', flush=True)
        # free prompt ids
        del ids
    del sess, mtp, eng
    gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--ckpt', default='v128', choices=['v127', 'v128'])
    ap.add_argument('--ctx', type=int, default=65536)
    ap.add_argument('--depths', default='0.15,0.50,0.85')
    ap.add_argument('--max-new', type=int, default=24)
    ap.add_argument('--warm', type=int, default=16)
    ap.add_argument('--timed', type=int, default=64)
    ap.add_argument('--seg', type=int, default=8192)
    args = ap.parse_args()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    depths = [float(x) for x in args.depths.split(',')]
    run_config(args.ckpt, args.ctx, depths, args.max_new, args.warm, args.timed, args.seg, out)


if __name__ == '__main__':
    main()
