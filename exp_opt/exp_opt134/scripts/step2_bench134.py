"""exp134 Step 2: heated concurrent decode throughput benchmark B=1..4 on v127/v128,
ctx=128 and ctx=2048 per slot, kv_dtype=int4, 128 generated tokens/slot.
Reports per-stream tok/s, aggregate tok/s, speedup vs B=1 K=0, step ms, peak VRAM."""
from __future__ import annotations
import os, sys, json, time, argparse, gc
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt134/scripts')]
import torch
from common134 import RES, V127, V128, PROMPTS, append, make_ctx
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_batch import Qwen4Batch
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step2_bench134.jsonl'
CKPTS = {'v127': V127, 'v128': V128}


@torch.no_grad()
def bench_b1(eng, ids, gen, warm=16):
    eng.reset_state(); eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
    cur = int(eng.get_argmax())
    for _ in range(warm):
        eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize(); cur = int(eng.get_argmax())
    t0 = time.perf_counter()
    for _ in range(gen):
        eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize(); cur = int(eng.get_argmax())
    wall = time.perf_counter() - t0
    return dict(tok_s=gen / wall, wall_s=wall, step_ms=wall / gen * 1000.0)


@torch.no_grad()
def bench_batch(eng, batch, idss, gen, warm=16):
    B = len(idss)
    cur = []
    for s, ids in enumerate(idss):
        eng.reset_state(); eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
        batch.copy_engine_to_slot(s)
        batch.hist_slots[s] = list(eng.hist)
        cur.append(int(eng.get_argmax()))
    for _ in range(warm):
        batch.step(cur); cur = [int(x) for x in batch.argmax_m[:B].detach().cpu().tolist()]
    t0 = time.perf_counter()
    for _ in range(gen):
        batch.step(cur); cur = [int(x) for x in batch.argmax_m[:B].detach().cpu().tolist()]
    wall = time.perf_counter() - t0
    return dict(per_stream_tok_s=B * gen / wall / B, aggregate_tok_s=B * gen / wall,
                wall_s=wall, step_ms=wall / gen * 1000.0)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpts', default='v127,v128')
    ap.add_argument('--ctxs', default='128,2048'); ap.add_argument('--gen', type=int, default=128)
    ap.add_argument('--warm', type=int, default=16)
    args = ap.parse_args()
    if OUT.exists():
        OUT.unlink()
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    # exp129-style heated decode throughput benchmark: one workload prompt per ctx,
    # replicated independently across B slots (all slots have isolated state/KV/GDN;
    # greedy outputs stay identical).  Step 1 parity and Step 3 server tests use
    # distinct prompts / staggered lengths.
    prompt = PROMPTS['coding']
    ctxs = [int(x) for x in args.ctxs.split(',')]
    b1_by = {}
    for name in args.ckpts.split(','):
        ck = CKPTS[name]
        t0 = time.time()
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        eng = Qwen4Engine(str(ck), max_ctx=8192, kv_dtype='int4', verbose=False, model_dir=str(md))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        batch = Qwen4Batch(eng, max_batch=4)
        batch.capture_graphs((2, 3, 4))
        load_s = time.time() - t0
        print(f'[bench134] {name} loaded {load_s:.1f}s vram {torch.cuda.memory_allocated()/2**30:.3f} GiB', flush=True)
        for ctx in ctxs:
            ids_ctx = make_ctx(tok, prompt, ctx)
            idss = [ids_ctx] * 4
            lens = [len(x) for x in idss]
            torch.cuda.reset_peak_memory_stats()
            r1 = bench_b1(eng, ids_ctx, args.gen, warm=args.warm)
            b1_by[(name, ctx)] = r1['tok_s']
            peak_a = torch.cuda.max_memory_allocated() / 2 ** 30
            peak_r = torch.cuda.max_memory_reserved() / 2 ** 30
            rec = dict(kind='bench134', ckpt=name, ctx=ctx, B=1, gen_tokens=args.gen,
                       warm=args.warm, per_stream_tok_s=round(r1['tok_s'], 3),
                       aggregate_tok_s=round(r1['tok_s'], 3), speedup_vs_b1=1.0,
                       step_ms=round(r1['step_ms'], 4),
                       peak_alloc_gib=round(peak_a, 4), peak_reserved_gib=round(peak_r, 4),
                       prompt_lens=lens, workload='coding', replicated=True,
                       load_s=round(load_s, 2))
            append(OUT, rec)
            for B in (2, 3, 4):
                torch.cuda.reset_peak_memory_stats()
                rb = bench_batch(eng, batch, idss[:B], args.gen, warm=args.warm)
                peak_a = torch.cuda.max_memory_allocated() / 2 ** 30
                peak_r = torch.cuda.max_memory_reserved() / 2 ** 30
                rec = dict(kind='bench134', ckpt=name, ctx=ctx, B=B, gen_tokens=args.gen,
                           warm=args.warm, per_stream_tok_s=round(rb['per_stream_tok_s'], 3),
                           aggregate_tok_s=round(rb['aggregate_tok_s'], 3),
                           speedup_vs_b1=round(rb['aggregate_tok_s'] / r1['tok_s'], 4),
                           step_ms=round(rb['step_ms'], 4),
                           peak_alloc_gib=round(peak_a, 4), peak_reserved_gib=round(peak_r, 4),
                           prompt_lens=lens[:B], workload='coding', replicated=True,
                           load_s=round(load_s, 2))
                append(OUT, rec)
        del batch, eng; gc.collect(); torch.cuda.empty_cache()
    # gate summary
    rows = [json.loads(l) for l in open(OUT) if l.strip()]
    rows = [r for r in rows if r.get('kind') == 'bench134']
    gate_rows = []
    ok_all = True
    for name in ('v127', 'v128'):
        vram_limit = 14.8 if name == 'v127' else 13.0
        for ctx in ctxs:
            r4 = next(r for r in rows if r['ckpt'] == name and r['ctx'] == ctx and r['B'] == 4)
            ok = bool(r4['aggregate_tok_s'] >= 260.0 and r4['speedup_vs_b1'] >= 2.1 and
                      max(r4['peak_alloc_gib'], r4['peak_reserved_gib']) <= vram_limit)
            ok_all = ok_all and ok
            gate_rows.append(dict(kind='bench_gate134', ckpt=name, ctx=ctx,
                                  b4_aggregate_tok_s=r4['aggregate_tok_s'],
                                  speedup_vs_b1=r4['speedup_vs_b1'],
                                  peak_alloc_gib=r4['peak_alloc_gib'],
                                  peak_reserved_gib=r4['peak_reserved_gib'],
                                  vram_limit_gib=vram_limit, target_agg=260.0,
                                  target_speedup=2.1, pass_all=ok))
    for r in gate_rows:
        append(OUT, r)
    print('STEP2 BENCH DONE all_ok', ok_all, flush=True)
    if not ok_all:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
