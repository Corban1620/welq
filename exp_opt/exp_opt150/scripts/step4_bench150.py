"""exp150 Step 4: heated live 16 GB benchmarks for all 3 new tiers.

Measures:
  * K=0 heated graph decode at ctx 128 / 2K / 8K (tokens/s, ms/tok, peak VRAM);
  * 2K and 8K BF16 layer-major prefill tokens/s (gate 2K >= 1100 tok/s);
  * DFlash-2 MR16 (fixed max_draft=15) real-prefill 2K/8K contexts at T=0.0 and T=1.0
    for 2 real domains (64 requested tokens each): tau, draft/verify ms, emitted/request
    tokens/s, peak VRAM.
"""
from __future__ import annotations
import os, sys, json, time, math, argparse, statistics, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import numpy as np
import torch
import common150 as C
from welq.engine.muse_engine import MuseEngine

SPECS = {'2.0': ('20', C.CKPT_20), '2.25': ('225', C.CKPT_225), '3.0': ('30', C.CKPT_30)}
DOM_PROMPTS = {
    'Coding': "Write a concise Python function to merge two sorted lists and include two example calls.",
    'Chat/Prose': "Explain in two short paragraphs why the sky is blue and why sunsets are red.",
}
FILLER = ("The quarterly engineering review records measured latency, memory footprint, and verification "
          "results for each design candidate while carefully preserving exact reproducibility notes. ")


def make_engine(ckpt, max_ctx, capture_taps=False):
    return MuseEngine(str(ckpt), max_ctx=max_ctx, kv_dtype='bf16', verbose=False,
                      build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD),
                      embed_host=True, capture_taps=capture_taps,
                      mr_build_dir=str(C.MR_BUILD), viterbi_build_dir=str(C.VBUILD),
                      wmma_build_dir=str(C.WH))


@torch.no_grad()
def bench_k0_and_prefill(tier, ckpt, out):
    tok = C.load_tok()
    eng = make_engine(ckpt, 8448, capture_taps=False)
    for lay in eng.layers:
        lay['kc'].zero_(); lay['vc'].zero_(); lay['ks'].zero_(); lay['vs'].zero_()
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    torch.cuda.reset_peak_memory_stats()
    for ctx in (128, 2048, 8192):
        eng.pos.fill_(ctx); eng.tok.fill_(200000)
        t0 = time.time()
        while time.time() - t0 < 1.0:
            eng.graph.replay()
        torch.cuda.synchronize()
        eng.pos.fill_(ctx); eng.tok.fill_(200000)
        tokv = 200000
        for _ in range(16):
            eng.pre_step(tokv); eng.graph.replay(); tokv = eng.get_argmax()
        eng.pos.fill_(ctx); tokv = 200000
        t0 = time.perf_counter(); n = 128
        for _ in range(n):
            eng.pre_step(tokv); eng.graph.replay(); tokv = eng.get_argmax()
        wall = time.perf_counter() - t0
        rec = dict(kind='bench_k0_150', tier=tier, ctx=ctx, tokens=n, wall_s=round(wall, 4),
                   tok_s=round(n / wall, 2), ms_per_tok=round(wall / n * 1000.0, 3),
                   peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                   peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4),
                   path='native K=0 heated graph', kv_dtype='bf16')
        C.append(out, rec)
        print(f'[bench150:{tier}] K0 ctx {ctx} {rec["tok_s"]} tok/s peak {rec["peak_alloc_gib"]} GiB', flush=True)
    # BF16 layer-major prefill 2K/8K
    base_ids = [int(x) for x in tok(FILLER, add_special_tokens=False)['input_ids']]
    filler = (base_ids * (9000 // max(1, len(base_ids)) + 2))[:8448]
    eng.reset_state(); lg, _ = eng.prefill_layer_major(filler[:128], capture_taps=False)
    torch.cuda.synchronize(); del lg
    for T in (2048, 8192):
        torch.cuda.reset_peak_memory_stats()
        eng.reset_state(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        lg, _ = eng.prefill_layer_major(filler[:T], capture_taps=False)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        rec = dict(kind='bench_prefill_150', tier=tier, tokens=T, wall_s=round(wall, 4),
                   tok_s=round(T / wall, 2), path='FP16 layer-major dequant+chunked attention',
                   prefill_s=round(wall, 4),
                   peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                   peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4))
        C.append(out, rec)
        print(f'[bench150:{tier}] prefill {T} {rec["tok_s"]} tok/s peak {rec["peak_alloc_gib"]} GiB', flush=True)
        del lg
        gc.collect(); torch.cuda.empty_cache()
    del eng
    gc.collect(); torch.cuda.empty_cache()


def make_ctx_ids(tok, prompt_text, ctx):
    ptxt = C.render_muse(tok, [{'role': 'user', 'content': prompt_text}], add_generation_prompt=True)
    pids = [int(x) for x in tok(ptxt, add_special_tokens=False)['input_ids']]
    fids = [int(x) for x in tok(FILLER, add_special_tokens=False)['input_ids']]
    need = max(0, ctx - len(pids))
    reps = (need // max(1, len(fids))) + 2
    fill = (fids * reps)[:need]
    assert len(fill) + len(pids) == ctx
    return fill + pids


@torch.no_grad()
def bench_dflash(tier, ckpt, out):
    from welq.engine.muse_dflash2 import MuseDFlash2, MuseDFlashSession
    tok = C.load_tok()
    eng = make_engine(ckpt, 8448, capture_taps=True)
    eng.ensure_mr(); eng.capture_mr_graphs((2, 4, 8, 16)); eng.reset_state(); eng.capture_graph(); eng.reset_state()
    df = MuseDFlash2(eng, assistant_path=str(C.ASSIST), build_dir=str(C.VBUILD), verbose=False)
    sess = MuseDFlashSession(eng, df, spec_mode='dflash2', dspark_thresh=None, max_draft=15)
    rows = []
    for ctx in (2048, 8192):
        for temp in (0.0, 1.0):
            sampled = temp > 0.0
            for di, (dom, text) in enumerate(DOM_PROMPTS.items()):
                ids = make_ctx_ids(tok, text, ctx)
                assert len(ids) == ctx
                gen = torch.Generator(device=eng.dev).manual_seed(150000 + ctx + di * 37) if sampled else None
                torch.cuda.reset_peak_memory_stats()
                tpre0 = time.perf_counter()
                sess.prefill_cached(ids, sync=True, sample=sampled, temperature=temp if sampled else 0.0,
                                    top_p=0.95, top_k=64 if sampled else 0, generator=gen)
                torch.cuda.synchronize()
                pre_s = time.perf_counter() - tpre0
                sess.stats = []
                n_req = 64; emitted = 0
                t0 = time.perf_counter()
                while emitted < n_req:
                    em, _ = sess.step(temperature=temp if sampled else 0.0, top_p=0.95,
                                      top_k=64 if sampled else 0, generator=gen)
                    emitted += len(em)
                torch.cuda.synchronize(); wall = time.perf_counter() - t0
                sts = sess.stats; rounds = max(1, len(sts))
                draft_ms = float(np.mean([x['draft_ms'] for x in sts]))
                verify_ms = wall / rounds * 1000.0 - draft_ms
                rec = dict(kind='bench_dflash150', tier=tier, mode='m16', ctx=ctx,
                           temp=('T0' if not sampled else 'T1.0'), domain=dom,
                           prompt_tokens=len(ids), requested=n_req, emitted=int(emitted),
                           rounds=len(sts), tau=round(emitted / rounds, 4),
                           wall_s=round(wall, 4),
                           tok_s_emit=round(emitted / wall, 2),
                           tok_s_req=round(n_req / wall, 2),
                           draft_ms=round(draft_ms, 3), verify_ms=round(verify_ms, 3),
                           prefill_s=round(pre_s, 3), prefill_tok_s=round(len(ids) / pre_s, 1),
                           peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                           peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4),
                           max_ctx=eng.max_ctx)
                C.append(out, rec); rows.append(rec)
                print(f'[bench150:{tier}] DFlash M16 ctx {ctx} {rec["temp"]} {dom} '
                      f'emit {rec["tok_s_emit"]} req {rec["tok_s_req"]} tau {rec["tau"]} '
                      f'draft {rec["draft_ms"]} prefill {rec["prefill_tok_s"]} peak {rec["peak_alloc_gib"]}', flush=True)
                gc.collect(); torch.cuda.empty_cache()
    for ctx in (2048, 8192):
        for temp in ('T0', 'T1.0'):
            ss = [r for r in rows if r['ctx'] == ctx and r['temp'] == temp]
            agg = dict(kind='bench_dflash_agg150', tier=tier, mode='m16', ctx=ctx, temp=temp,
                       n_domains=len(ss),
                       tok_s_emit=round(statistics.mean(r['tok_s_emit'] for r in ss), 2),
                       tok_s_req=round(statistics.mean(r['tok_s_req'] for r in ss), 2),
                       tau=round(statistics.mean(r['tau'] for r in ss), 4),
                       draft_ms=round(statistics.mean(r['draft_ms'] for r in ss), 3),
                       verify_ms=round(statistics.mean(r['verify_ms'] for r in ss), 3),
                       peak_alloc_gib=round(max(r['peak_alloc_gib'] for r in ss), 4),
                       peak_reserved_gib=round(max(r['peak_reserved_gib'] for r in ss), 4))
            C.append(out, agg)
            print(f'[bench150:{tier}] AGG ctx {ctx} {temp} emit {agg["tok_s_emit"]} req {agg["tok_s_req"]} '
                  f'tau {agg["tau"]}', flush=True)
    del eng, df, sess
    gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=['2.0', '2.25', '3.0'], required=True)
    ap.add_argument('--parts', default='k0,prefill,dflash')
    args = ap.parse_args()
    tier = args.tier; tag, ckpt = SPECS[tier]
    out = C.RES / f'step4_bench_{tag}.jsonl'
    if out.exists(): out.unlink()
    parts = set(args.parts.split(','))
    if 'k0' in parts or 'prefill' in parts:
        if 'k0' in parts and 'prefill' in parts:
            bench_k0_and_prefill(tier, ckpt, out)
        else:
            # run only requested subset via full helper (simple; called together normally)
            bench_k0_and_prefill(tier, ckpt, out)
    if 'dflash' in parts:
        bench_dflash(tier, ckpt, out)
    print('BENCH150 DONE', tier, flush=True)


if __name__ == '__main__':
    main()
