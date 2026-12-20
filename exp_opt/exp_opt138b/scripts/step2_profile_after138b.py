"""exp138b: after-optimization ms/GB/s component profile for Muse K=0, DFlash, prefill."""
from __future__ import annotations
import os, sys, json, time, argparse, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138b/scripts')]
import numpy as np, torch
import common138b as C
from torch.profiler import profile, ProfilerActivity


def make_engine(max_ctx=8448, capture_taps=False):
    from welq.engine.muse_engine import MuseEngine
    eng = MuseEngine(str(C.CKPT), max_ctx=max_ctx, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD),
                     embed_host=True, capture_taps=capture_taps, mr_build_dir=str(C.MR_BUILD),
                     viterbi_build_dir=str(C.VBUILD))
    return eng


@torch.no_grad()
def profile_k0(out, dev):
    eng = make_engine(8448)
    for lay in eng.layers:
        lay['kc'].zero_(); lay['vc'].zero_(); lay['ks'].zero_(); lay['vs'].zero_()
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True)
    for ctx in (128, 2048, 8192):
        eng.pos.fill_(ctx); eng.tok.fill_(200000)
        t0 = time.time()
        while time.time() - t0 < 2.0:
            eng.graph.replay()
        torch.cuda.synchronize()
        ts = []
        for _ in range(20):
            e0.record(); eng.graph.replay(); e1.record(); torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        graph_ms = float(np.median(ts))
        tw = []
        for _ in range(16):
            eng.pos.fill_(ctx); t0 = time.perf_counter()
            eng.pre_step(200000); eng.graph.replay(); int(eng.get_argmax())
            tw.append((time.perf_counter() - t0) * 1000.0)
        live_ms = float(np.median(tw))
        N = 5
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(N):
                eng.pos.fill_(ctx); eng.graph.replay()
            torch.cuda.synchronize()
        cats = {}
        rows = []
        for ev in prof.key_averages():
            us = getattr(ev, 'self_device_time_total', 0.0) / N
            if us <= 0: continue
            n = ev.key; ms = us / 1000.0
            cat = 'other_kernels'
            if 'dense_lds64_row' in n: cat = 'dense_direct_ms'
            elif 'dense_lds64_epi' in n: cat = 'dense_epilogue_ms'
            elif 'dense_lut4k' in n or 'dense_col256' in n or 'dense_epilogue_kernel' in n: cat = 'dense_non_direct_ms'
            elif 'muse_lmhead' in n: cat = 'lmhead_ms'
            elif 'attn_split' in n or 'attn_combine' in n: cat = 'attn_ms'
            elif any(x in n for x in ('rmsnorm', 'norm_had', 'had512', 'had2048', 'postnorm', 'silu', 'vec_add', 'kv_write')): cat = 'norms_had_kv_ms'
            elif 'elementwise' in n or 'tanh' in n or 'copyBuffer' in n: cat = 'logit_post_ms'
            cats[cat] = cats.get(cat, 0.0) + ms
            if ms * N > 5.0:
                rows.append(dict(kind='profile_kernel_after138b', ctx=ctx, name=n[:140],
                                 ms_per_token=round(ms, 5), count=int(ev.count // N)))
        dens = cats.get('dense_direct_ms', 0.0) + cats.get('dense_epilogue_ms', 0.0) + cats.get('dense_non_direct_ms', 0.0)
        rec = dict(kind='profile_k0_after138b', ctx=ctx, graph_ms=round(graph_ms, 4),
                   live_ms=round(live_ms, 4), tok_s_graph=round(1000.0 / graph_ms, 2),
                   tok_s_live=round(1000.0 / live_ms, 2),
                   dense_ms=round(dens, 4), dense_gb_s=round(7.876e9 / dens / 1e6, 1),
                   dense_direct_ms=round(cats.get('dense_direct_ms', 0.0), 4),
                   dense_epilogue_ms=round(cats.get('dense_epilogue_ms', 0.0), 4),
                   dense_non_direct_ms=round(cats.get('dense_non_direct_ms', 0.0), 4),
                   lmhead_ms=round(cats.get('lmhead_ms', 0.0), 4),
                   attn_ms=round(cats.get('attn_ms', 0.0), 4),
                   norms_had_kv_ms=round(cats.get('norms_had_kv_ms', 0.0), 4),
                   other_ms=round(cats.get('other_kernels', 0.0) + cats.get('logit_post_ms', 0.0), 4),
                   profiled_sum_ms=round(sum(cats.values()), 4),
                   graph_gap_ms=round(graph_ms - sum(cats.values()), 4))
        C.append(out, rec)
        for r in rows: C.append(out, r)
        print(f'[prof138b-after] ctx{ctx}: graph {graph_ms:.2f}ms live {1000/live_ms:.2f} tok/s '
              f'dense {dens:.2f}ms {rec["dense_gb_s"]}GB/s lmhead {rec["lmhead_ms"]:.2f} '
              f'attn {rec["attn_ms"]:.2f} norms {rec["norms_had_kv_ms"]:.2f} gap {rec["graph_gap_ms"]:.2f}', flush=True)
    return eng


@torch.no_grad()
def profile_dflash(out, dev):
    from welq.engine.muse_dflash2 import MuseDFlash2, MuseDFlashSession
    eng = make_engine(4096, capture_taps=True)
    eng.ensure_mr(); eng.capture_mr_graphs((8,)); eng.reset_state(); eng.capture_graph(); eng.reset_state()
    for lay in eng.layers:
        lay['kc'].zero_(); lay['vc'].zero_(); lay['ks'].zero_(); lay['vs'].zero_()
    e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True)
    for ctx in (128, 2048):
        eng.pos.fill_(ctx)
        eng.mr_pos.fill_(ctx)
        for _ in range(3): eng.mr_graphs[8].replay()
        torch.cuda.synchronize(); ts = []
        for _ in range(10):
            e0.record(); eng.mr_graphs[8].replay(); e1.record(); torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        verify_gpu = float(np.median(ts))
        tw = []
        for _ in range(10):
            eng.mr_pos.fill_(ctx); t0 = time.perf_counter()
            eng.mr_graphs[8].replay(); torch.cuda.synchronize()
            tw.append((time.perf_counter() - t0) * 1000.0)
        verify_wall = float(np.median(tw))
        C.append(out, dict(kind='profile_dflash_after138b', ctx=ctx, M=8, K=7,
                           verify_body_gpu_ms=round(verify_gpu, 3),
                           verify_body_wall_ms=round(verify_wall, 3)))
        print(f'[prof138b-after] DFlash MR8 verify ctx{ctx}: gpu {verify_gpu:.2f}ms wall {verify_wall:.2f}ms', flush=True)
    df = MuseDFlash2(eng, assistant_path=str(C.ASSIST), build_dir=str(C.VBUILD), verbose=False)
    for lay in df.layers:
        lay['ctx_k'].zero_(); lay['ctx_v'].zero_()
    df.ctx_pos.fill_(-10 ** 9); df.pos = 0; df.taps_count = 0
    for ctx in (128, 2048):
        win = df.window
        df.ctx_pos.fill_(-10 ** 9)
        pos = torch.arange(max(0, ctx - win), ctx, dtype=torch.long, device=dev)
        df.ctx_pos.index_copy_(0, torch.remainder(pos, win), pos)
        df.pos = ctx; df.taps_count = ctx
        df.draft(200000, ctx); torch.cuda.synchronize()
        tw = []; tg = []
        for _ in range(10):
            t0 = time.perf_counter(); df.draft(200000, ctx)
            tw.append((time.perf_counter() - t0) * 1000.0)
            e0.record(); df.draft(200000, ctx); e1.record(); torch.cuda.synchronize()
            tg.append(e0.elapsed_time(e1))
        C.append(out, dict(kind='profile_draft_after138b', ctx=ctx, draft_wall_ms=round(float(np.median(tw)), 3),
                           draft_gpu_ms=round(float(np.median(tg)), 3)))
        print(f'[prof138b-after] draft ctx{ctx}: wall {np.median(tw):.2f}ms gpu {np.median(tg):.2f}ms', flush=True)


@torch.no_grad()
def profile_prefill(out, dev):
    eng = make_engine(8448)
    tok = C.load_tok()
    base = [int(x) for x in tok('The quick brown fox jumps over the lazy dog while noting technical details. ', add_special_tokens=False)['input_ids']]
    filler = (base * (8448 // len(base) + 2))[:8448]
    for T in (155, 2048, 8192):
        eng.reset_state(); torch.cuda.synchronize(); t0 = time.perf_counter()
        eng.prefill_layer_major(filler[:T], capture_taps=False); torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        C.append(out, dict(kind='profile_prefill_after138b', tokens=T, wall_s=round(wall, 4),
                           tok_s=round(T / wall, 2)))
        print(f'[prof138b-after] prefill T{T}: {wall:.3f}s {T/wall:.1f} tok/s', flush=True)
        gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--reset', action='store_true')
    args = ap.parse_args()
    out = C.RES / 'step2_profile_after138b.jsonl'
    if out.exists(): out.unlink()
    dev = torch.device('cuda:0')
    profile_k0(out, dev)
    gc.collect(); torch.cuda.empty_cache()
    profile_dflash(out, dev)
    gc.collect(); torch.cuda.empty_cache()
    profile_prefill(out, dev)
    print('PROFILE AFTER 138B DONE', flush=True)


if __name__ == '__main__':
    main()
