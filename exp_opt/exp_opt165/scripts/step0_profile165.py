"""exp165 Step 0: baseline profile (K0, MR8, MR16 fallback, draft, T=1 sampling)."""
from __future__ import annotations
import os, sys, json, time, re, collections
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt165/scripts')]
import numpy as np, torch
import common165 as C
from torch.profiler import profile, ProfilerActivity


def ev_ms(fn, n=10, warm=2):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True)
    e0.record()
    for _ in range(n): fn()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n


@torch.no_grad()
def main():
    out = C.RES / 'step0_profile165.jsonl'
    if out.exists(): out.unlink()
    dev = torch.device('cuda:0'); torch.set_grad_enabled(False)
    os.environ['WELQ_MUSE_WMMA_BUILD_DIR'] = str(C.WMAA_BUILD)
    from welq.engine.muse_engine import MuseEngine
    from welq.engine.muse_dflash2 import MuseDFlash2, MuseDFlashSession, filtered_probs
    eng = MuseEngine(str(C.CKPT), max_ctx=8448, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD),
                     embed_host=True, capture_taps=True, mr_build_dir=str(C.MR_BUILD),
                     viterbi_build_dir=str(C.VBUILD))
    for lay in eng.layers:
        lay['kc'].zero_(); lay['vc'].zero_(); lay['ks'].zero_(); lay['vs'].zero_()
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    for ctx in (128, 8192):
        eng.pos.fill_(ctx); eng.tok.fill_(200000)
        g = ev_ms(lambda: eng.graph.replay(), n=15, warm=2)
        C.append(out, dict(kind='profile_k0_165', ctx=ctx, graph_ms=round(g, 4),
                           tok_s_graph=round(1000 / g, 2)))
    eng.ensure_mr(); eng.capture_mr_graphs((8, 16)); torch.cuda.synchronize()
    for MR in (8, 16):
        for ctx in (128, 2048):
            eng._mr_pos_cpu[0] = ctx - 1; eng.mr_pos.copy_(eng._mr_pos_cpu); eng.mr_pos_val = ctx - 1
            g = ev_ms(lambda: eng.mr_graphs[MR].replay(), n=10, warm=2)
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                eng.mr_graphs[MR].replay(); torch.cuda.synchronize()
            cats = collections.defaultdict(float)
            for ev in prof.key_averages():
                nm = ev.key
                ms = (getattr(ev, 'self_device_time_total', getattr(ev, 'self_cuda_time_total', 0.0)) or 0.0) / 1e3
                if ms <= 0: continue
                if 'dense_' in nm: cats['dense'] += ms
                elif 'muse_attn' in nm: cats['attn'] += ms
                elif 'muse_lmhead' in nm: cats['lmhead'] += ms
                elif 'muse_' in nm: cats['muse_other'] += ms
                else: cats['other'] += ms
            C.append(out, dict(kind='profile_mr_165', MR=MR, ctx=ctx, gpu_ms=round(g, 4),
                               cats={k: round(v, 4) for k, v in sorted(cats.items())}))
            print('[prof165] MR', MR, ctx, round(g, 2), {k: round(v, 2) for k, v in cats.items()}, flush=True)
    df = MuseDFlash2(eng, assistant_path=str(C.ASSIST), build_dir=str(C.VBUILD), verbose=False)
    for ctx in (128, 2048):
        for lay in df.layers:
            lay['ctx_k'].zero_(); lay['ctx_v'].zero_()
        win = df.window; df.ctx_pos.fill_(-10**9)
        positions = torch.arange(max(0, ctx - win), ctx, dtype=torch.long, device=dev)
        df.ctx_pos.index_copy_(0, torch.remainder(positions, win), positions)
        df.pos = ctx; df.taps_count = ctx
        for _ in range(3): d, conf = df.draft(200000, ctx)
        torch.cuda.synchronize()
        w = []
        for _ in range(12):
            t0 = time.perf_counter(); d, conf = df.draft(200000, ctx); w.append((time.perf_counter() - t0) * 1e3)
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            df.draft(200000, ctx); torch.cuda.synchronize()
        cats = collections.defaultdict(float)
        for ev in prof.key_averages():
            nm = ev.key
            ms = (getattr(ev, 'self_device_time_total', getattr(ev, 'self_cuda_time_total', 0.0)) or 0.0) / 1e3
            if ms <= 0: continue
            if 'dense_' in nm: cats['dense_mr'] += ms
            elif 'muse_lmhead' in nm: cats['draft_lmhead'] += ms
            elif 'muse_selector_walk' in nm: cats['selector_walk'] += ms
            else: cats['torch_ops_attn_conv'] += ms
        C.append(out, dict(kind='profile_draft_165', ctx=ctx, draft_wall_ms=round(float(np.median(w)), 3),
                           draft_samples_ms=round(float(np.median(w)), 3), cats={k: round(v, 4) for k, v in sorted(cats.items())}))
        print('[prof165] DRAFT', ctx, round(float(np.median(w)), 2), {k: round(v, 2) for k, v in cats.items()}, flush=True)
    # T=1 sampling cost on [M,V] logits (top_k=64, top_p=.95)
    sess = MuseDFlashSession(eng, df, spec_mode='dflash2', dspark_thresh=None, max_draft=15)
    for M in (4, 8, 16):
        logits = torch.randn((M, eng.V), device=dev) * 2.0
        gen = torch.Generator(device=dev).manual_seed(7)
        t0 = time.perf_counter()
        n = 20
        for _ in range(n):
            toks = sess._sample_rows(logits, 1.0, 0.95, 64, gen)
        torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / n * 1000.0
        C.append(out, dict(kind='profile_sample165', M=M, sample_rows_ms=round(dt, 3)))
        print('[prof165] SAMPLE M', M, round(dt, 2), 'ms', flush=True)
    C.append(out, dict(kind='profile_summary165', vram=eng.vram_gib(), done=True))
    print('PROFILE165 DONE', flush=True)


if __name__ == '__main__':
    main()
