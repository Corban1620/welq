"""exp145 Step 5: ultra-long 256K / 512K / 1M tiered-KV NIAH + speed benchmark (v127)."""
from __future__ import annotations
import os, sys, json, time, gc, argparse, resource
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt' / 'exp_opt147' / 'scripts'))
import common147 as _C
from common147 import RES, V127, load_tok, append, run_env
DSPINE_PACKED = _C.DSPINE_INT8
os.environ.update({k: str(v) for k, v in run_env().items() if k != 'PATH'})
import torch
DFLASH_DIR = ROOT / 'exp_opt/exp_opt137/work/dflash2'
PASSKEY = '482917'
FILLER = ("In the quiet archive room the clerk records every ledger entry carefully, compares the totals twice, "
          "and returns the heavy cabinet key to its locked drawer before closing the shutter for the night. ")


def build_niah_ids(tok, ctx, depth=0.5, passkey=PASSKEY):
    unit_ids = [int(x) for x in tok.encode(FILLER, add_special_tokens=False)]
    reps = (ctx + 64 + len(unit_ids) - 1) // len(unit_ids)
    filler_ids = (unit_ids * reps)[:ctx + 64]
    pk_ids = [int(x) for x in tok.encode(
        f" The secret passkey is {passkey}. Remember this number. ", add_special_tokens=False)]
    q_ids = [int(x) for x in tok.encode(
        "\nQuestion: What is the secret passkey? Answer: The secret passkey is",
        add_special_tokens=False)]
    d = max(1, int(ctx * float(depth)))
    remain = ctx - d - len(pk_ids) - len(q_ids)
    assert remain > 0, (ctx, depth, len(pk_ids), len(q_ids))
    ids = filler_ids[:d] + pk_ids + filler_ids[d:d + remain] + q_ids
    assert len(ids) == ctx, (len(ids), ctx)
    return ids


def peak_rss_gib():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 4)


def _sample_tok(eng, gen):
    from welq.engine.spec_sampling import filter_probs_logits, sample_probs_from_probs
    p = filter_probs_logits(eng.logits, 1.0, 0.95, 0.0)
    return int(sample_probs_from_probs(p, generator=gen).item())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ctx', type=int, default=262144)
    ap.add_argument('--frac', type=float, default=1.0)
    ap.add_argument('--idx-dtype', default='fp8')
    ap.add_argument('--mode', choices=['k0', 'dflash2', 'dspine2'], required=True)
    ap.add_argument('--ntok', type=int, default=24)
    ap.add_argument('--depth', type=float, default=0.5)
    ap.add_argument('--greedy', action='store_true')
    ap.add_argument('--out', default=str(RES / 'step2_ultralong147.jsonl'))
    ap.add_argument('--max-ctx-override', type=int, default=0)
    ap.add_argument('--seg', type=int, default=2048)
    args = ap.parse_args()
    tok = load_tok()
    ids = build_niah_ids(tok, args.ctx, args.depth)
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    os.environ['WELQ_VERIFY_EAGER'] = '1'
    md = resolve_model_dir(None)
    mc = int(args.max_ctx_override) if args.max_ctx_override else args.ctx + 64
    max_frac = args.frac
    if args.ctx > 266240 and max_frac >= 1.0:
        max_frac = 0.5
    t0 = time.time()
    eng = Qwen4Engine(str(V127), max_ctx=mc, kv_dtype='int4', verbose=False, model_dir=str(md),
                      kv_vram_fraction=max_frac, qsa_indexer_dtype=args.idx_dtype,
                      engram_offload='ram', prefill_head_alias=True)
    load_s = time.time() - t0
    if args.mode == 'k0' and max_frac >= 1.0:
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
    print(f'[ultra147] loaded ctx={args.ctx} frac={max_frac} idx={args.idx_dtype} mode={args.mode} '
          f'load={load_s:.1f}s mem={torch.cuda.memory_allocated()/2**30:.2f} GiB', flush=True)
    gen = torch.Generator(device=eng.device); gen.manual_seed(145515)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    prefill_s = None; out = []; stats = []; decode_s = 0.0
    if args.mode == 'k0':
        eng.reset_state()
        t1 = time.perf_counter()
        seg = int(args.seg)
        pos = 0
        while pos < len(ids):
            end = min(len(ids), pos + seg)
            eng.prefill_chunked(ids[pos:end], chunk_size=256, resume=(pos > 0))
            pos = end
        torch.cuda.synchronize(); prefill_s = time.perf_counter() - t1
        for _a in ('_w_scratch', '_w_scratch_lo'):
            if hasattr(eng, _a):
                delattr(eng, _a)
        torch.cuda.empty_cache()
        if getattr(eng, 'tiered_mirror', None) is None and hasattr(eng, 'ensure_head_gpu'):
            eng.ensure_head_gpu()
        cur = int(eng.get_argmax()) if args.greedy else _sample_tok(eng, gen)
        out = [cur]; t2 = time.perf_counter()
        while len(out) < args.ntok:
            eng.pre_step(cur); torch.cuda.synchronize()
            if eng.graph is not None:
                eng.graph.replay()
            else:
                eng._forward_ops()
            torch.cuda.synchronize()
            cur = int(eng.get_argmax()) if args.greedy else _sample_tok(eng, gen)
            out.append(cur)
        decode_s = time.perf_counter() - t2
    else:
        sess = None
        if args.mode == 'dflash2':
            from welq.engine.qwen4_dflash2 import Qwen4DFlash2
            from welq.engine.qwen4_dflash_spec import Qwen4DFlashSession
            df = Qwen4DFlash2(eng, model_dir=DFLASH_DIR, verbose=False, quant='bf16')
            sess = Qwen4DFlashSession(eng, df, spec_mode='dflash2', dspark_thresh=None, verbose=False)
        elif args.mode == 'dspine2':
            from welq.engine.qwen4_dspine2 import Qwen4DSpine2DraftModel
            from welq.engine.qwen4_dspine2_spec import Qwen4DSpine2Session
            draft = Qwen4DSpine2DraftModel.from_int8(DSPINE_PACKED, target_engine=None, device=eng.device)
            sess = Qwen4DSpine2Session(eng, draft, spec_mode='dspine2', dspark_thresh=None, verbose=False)
            sess.use_draft_graph = False  # eager draft is within 5% speed and saves graph-pool VRAM at ultra-long ctx
        t1 = time.perf_counter()
        pending = int(sess.prefill_cached(ids, chunk_size=256, segment_size=int(args.seg), sync=True,
                                          sample=not args.greedy, temperature=1.0, top_p=0.95,
                                          top_k=0, generator=gen))
        torch.cuda.synchronize(); prefill_s = time.perf_counter() - t1
        for _a in ('_w_scratch', '_w_scratch_lo'):
            if hasattr(eng, _a):
                delattr(eng, _a)
        torch.cuda.empty_cache()
        if hasattr(eng, 'ensure_head_gpu'):
            eng.ensure_head_gpu()
        if args.mode == 'dspine2':
            gw = torch.Generator(device=eng.device); gw.manual_seed(145889)
            kw = sess.adapter.prepare_draft_inputs(pending, int(eng.pos.item()))
            sess._draft_call(kw, sampled=not args.greedy, temperature=1.0, top_p=0.95,
                             top_k=0, generator=gw)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        out = [pending]; skip = True; t2 = time.perf_counter(); st0 = len(sess.stats)
        while len(out) < args.ntok:
            if args.greedy:
                em, _ = sess.step()
            else:
                em, _ = sess.step_sampled(temperature=1.0, top_p=0.95, top_k=0, generator=gen)
            em = [int(x) for x in em]
            if skip:
                em = em[1:]; skip = False
            out.extend(em[:args.ntok - len(out)])
        decode_s = time.perf_counter() - t2
        stats = sess.stats[st0:]
    text = tok.decode(out, skip_special_tokens=True)
    niah_exact = bool(PASSKEY in text)
    rounds = max(1, len(stats))
    tau = 1.0 if args.mode == 'k0' else round(sum(int(s.get('emitted', 0)) for s in stats) / rounds, 4)
    rec = dict(kind='ultralong147', ckpt='v127', mode=args.mode, ctx=args.ctx,
               kv_vram_fraction=max_frac, requested_frac=args.frac, qsa_indexer_dtype=args.idx_dtype,
               depth=args.depth, prompt_tokens=len(ids), generated_tokens=len(out),
               temperature=0.0 if args.greedy else 1.0, top_p=1.0 if args.greedy else 0.95,
               load_s=round(load_s, 2), prefill_s=round(prefill_s, 3),
               prefill_tok_s=round(len(ids) / max(prefill_s, 1e-9), 2),
               decode_s=round(decode_s, 4), emit_tok_s=round(len(out) / max(decode_s, 1e-9), 3),
               tau=tau, rounds=len(stats),
               draft_ms=round(sum(float(s.get('draft_ms', 0.0)) for s in stats) / rounds, 3),
               verify_ms=round(sum(float(s.get('verify_ms', 0.0)) for s in stats) / rounds, 3),
               niah_exact=niah_exact, answer=text[:240],
               peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
               peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4),
               peak_host_rss_gib=peak_rss_gib(),
               sparse_ddr5_miss_pct=(eng.tier_stats()['miss_pct'] if max_frac < 1.0 else 0.0),
               tier_stats=(eng.tier_stats() if max_frac < 1.0 else None),
               mirror_gpu_gib=round((eng.tiered_mirror.gpu_bytes/2**30) if getattr(eng,'tiered_mirror',None) is not None else 0.0,4),
               mirror_host_gib=round((eng.tiered_mirror.host_bytes/2**30) if getattr(eng,'tiered_mirror',None) is not None else 0.0,4),
               miss_metric='gpu_mirror_staging_misses' if max_frac < 1.0 else 'gpu_resident',
               out_ids=[int(x) for x in out])
    append(Path(args.out), rec)
    print(f"[ultra147] {args.mode} ctx={args.ctx} frac={max_frac} prefill={rec['prefill_tok_s']} tok/s "
          f"NIAH={niah_exact} tau={tau} tok/s={rec['emit_tok_s']} peak={rec['peak_alloc_gib']}/{rec['peak_reserved_gib']} GiB "
          f"rss={rec['peak_host_rss_gib']} GiB", flush=True)


if __name__ == '__main__':
    main()
