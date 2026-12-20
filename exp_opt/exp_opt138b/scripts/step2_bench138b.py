"""exp138b: K0 / DFlash real-workload / prefill / VRAM benchmarks."""
from __future__ import annotations
import os, sys, json, time, math, argparse, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138b/scripts')]
import numpy as np, torch, common138b as C

PROMPTS = {
    'Coding': "Write a concise Python function to merge two sorted lists and include two example calls.",
    'Tools': "Return a JSON array of three get_weather tool calls for Paris, London and Tokyo.",
    'Math': "Compute 17 * 23 step by step and explain each arithmetic step concisely.",
    'Chat': "Explain in two short paragraphs why the sky is blue and why sunsets are red.",
}


def make_engine(max_ctx, capture_taps=False):
    from welq.engine.muse_engine import MuseEngine
    return MuseEngine(str(C.CKPT), max_ctx=max_ctx, kv_dtype='bf16', verbose=False,
                      build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD),
                      embed_host=True, capture_taps=capture_taps, mr_build_dir=str(C.MR_BUILD),
                      viterbi_build_dir=str(C.VBUILD))


@torch.no_grad()
def bench_k0(out):
    eng = make_engine(8448)
    for lay in eng.layers:
        lay['kc'].zero_(); lay['vc'].zero_(); lay['ks'].zero_(); lay['vs'].zero_()
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    torch.cuda.reset_peak_memory_stats()
    for ctx in (128, 2048, 8192):
        eng.pos.fill_(ctx); eng.tok.fill_(200000)
        # sustained boost warmup
        t0 = time.time()
        while time.time() - t0 < 1.5: eng.graph.replay()
        torch.cuda.synchronize()
        eng.pos.fill_(ctx)
        tok = 200000
        for _ in range(32):
            eng.pre_step(tok); eng.graph.replay(); tok = eng.get_argmax()
        eng.pos.fill_(ctx); tok = 200000
        t0 = time.perf_counter(); n = 128
        for _ in range(n):
            eng.pre_step(tok); eng.graph.replay(); tok = eng.get_argmax()
        wall = time.perf_counter() - t0
        rec = dict(kind='speed_k0_138b', ctx=ctx, tokens=n, wall_s=round(wall, 4),
                   tok_s=round(n / wall, 2), ms_per_tok=round(wall / n * 1000.0, 3),
                   peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                   peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4))
        C.append(out, rec)
        print('[bench138b] K0 ctx', ctx, rec['tok_s'], 'tok/s', flush=True)
    return eng


@torch.no_grad()
def bench_dflash(out):
    from welq.engine.muse_dflash2 import MuseDFlash2, MuseDFlashSession
    tok = C.load_tok()
    eng = make_engine(4096, capture_taps=True)
    eng.ensure_mr(); eng.capture_mr_graphs((8,)); eng.reset_state(); eng.capture_graph(); eng.reset_state()
    df = MuseDFlash2(eng, assistant_path=str(C.ASSIST), build_dir=str(C.VBUILD), verbose=False)
    sess = MuseDFlashSession(eng, df, spec_mode='dflash2', dspark_thresh=None, max_draft=7)
    torch.cuda.reset_peak_memory_stats()
    for temp in (0.0, 1.0):
        rows = []
        for di, (dom, text) in enumerate(PROMPTS.items()):
            txt = C.render_muse(tok, [{'role': 'user', 'content': text}], add_generation_prompt=True)
            ids = [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']]
            gen = None
            sampled = temp > 0.0
            if sampled: gen = torch.Generator(device=eng.dev).manual_seed(910000 + di * 37)
            t0 = time.perf_counter()
            sess.prefill_cached(ids, sample=sampled, temperature=temp if sampled else 0.0,
                                top_p=0.95, top_k=64 if sampled else 0, generator=gen)
            torch.cuda.synchronize(); pre_s = time.perf_counter() - t0
            n_req = 64; emitted = 0; s0 = len(sess.stats)
            t0 = time.perf_counter()
            while emitted < n_req:
                em, _ = sess.step(temperature=temp, top_p=0.95, top_k=64 if sampled else 0, generator=gen)
                emitted += len(em)
            wall = time.perf_counter() - t0
            sts = sess.stats[s0:]
            rounds = max(1, len(sts))
            rec = dict(kind='speed_dflash_138b', domain=dom, temp=f'T{temp}', context_mode='real_prefill',
                       ctx=len(ids), prompt_tokens=len(ids), emitted=emitted, rounds=len(sts),
                       tau=round(emitted / rounds, 4), wall_s=round(wall, 4),
                       tok_s=round(emitted / wall, 2), tok_s_emitted=round(emitted / wall, 2),
                       draft_ms=round(float(np.mean([s['draft_ms'] for s in sts])), 3),
                       step_ms=round(wall / rounds * 1000.0, 3), prefill_s=round(pre_s, 3))
            rows.append(rec); C.append(out, rec)
            print('[bench138b] DFlash', dom, f'T{temp}', 'tau', rec['tau'], 'tok/s', rec['tok_s'],
                  'draft', rec['draft_ms'], 'prefill', rec['prefill_s'], flush=True)
        agg = dict(kind='speed_dflash_agg_138b', temp=f'T{temp}', n_prompts=len(rows),
                   tau=round(float(np.mean([r['tau'] for r in rows])), 4),
                   tok_s=round(float(np.mean([r['tok_s'] for r in rows])), 2),
                   tok_s_emitted=round(float(np.mean([r['tok_s_emitted'] for r in rows])), 2),
                   draft_ms=round(float(np.mean([r['draft_ms'] for r in rows])), 3),
                   peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                   peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4))
        C.append(out, agg)
        print('[bench138b] DFlash AGG', f'T{temp}', agg, flush=True)


@torch.no_grad()
def bench_prefill(out):
    tok = C.load_tok()
    base = [int(x) for x in tok('The quick brown fox jumps over the lazy dog while noting technical details. ', add_special_tokens=False)['input_ids']]
    filler = (base * (8448 // len(base) + 2))[:8448]
    eng = make_engine(8448)
    for T in (2048, 8192):
        eng.reset_state(); torch.cuda.synchronize(); t0 = time.perf_counter()
        eng.prefill_layer_major(filler[:T], capture_taps=False); torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        rec = dict(kind='speed_prefill_138b', tokens=T, wall_s=round(wall, 4),
                   tok_s=round(T / wall, 2), path='FP16 layer-major dequant+chunked attention',
                   pass_speed=bool(T / wall >= 1000.0),
                   peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                   peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4))
        C.append(out, rec); print('[bench138b] prefill', T, rec['tok_s'], 'tok/s', flush=True)
        gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--parts', default='k0,dflash,prefill'); ap.add_argument('--reset', action='store_true')
    args = ap.parse_args(); out = C.RES / 'step2_bench138b.jsonl'
    if args.reset and out.exists(): out.unlink()
    parts = set(args.parts.split(','))
    if 'k0' in parts:
        bench_k0(out); gc.collect(); torch.cuda.empty_cache()
    if 'dflash' in parts:
        bench_dflash(out); gc.collect(); torch.cuda.empty_cache()
    if 'prefill' in parts:
        bench_prefill(out)
    print('BENCH 138B DONE', flush=True)


if __name__ == '__main__':
    main()
