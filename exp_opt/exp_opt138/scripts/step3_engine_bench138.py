"""exp138 Step 3: native Muse engine decode speed / VRAM / prefill / DFlash speed benchmarks.

All decode benchmarks use the single captured hipGraph decode path; heated 32-step warmup
then 128-token timed generation. Context caches are zero-initialized and pos set to the
target context length (decode-speed probe at that context capacity).
"""
from __future__ import annotations
import os, sys, json, time, gc, argparse, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138/scripts')]
import torch
import common138 as C


def make_engine(max_ctx, kv_dtype, embed_host=False, capture_taps=False):
    from welq.engine.muse_engine import MuseEngine
    if not embed_host and not capture_taps:
        embed_host = True  # offload 2.69 GB embedding table to host RAM for <=11 GiB gate
    eng = MuseEngine(str(C.CKPT), max_ctx=max_ctx, kv_dtype=kv_dtype, verbose=False,
                     build_dir=str(C.WORK / 'extbuild_muse138'),
                     gemv_build_root=str(C.WORK / 'extbuild_gemv138'),
                     embed_host=embed_host, capture_taps=capture_taps)
    # zero caches to make synthetic context context values finite
    for lay in eng.layers:
        lay['kc'].zero_(); lay['vc'].zero_(); lay['ks'].zero_(); lay['vs'].zero_()
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    return eng


@torch.no_grad()
def bench_decode(eng, ctx, n=128, warm=32):
    eng.pos.fill_(int(ctx))
    eng.tok.fill_(200000)
    # warmup
    for _ in range(warm):
        eng.graph.replay(); torch.cuda.synchronize()
    # ensure pos doesn't exceed; reset to ctx for timed
    eng.pos.fill_(int(ctx))
    tok = 200000
    t0 = time.perf_counter()
    for _ in range(n):
        eng.pre_step(tok)
        eng.graph.replay()
        tok = eng.get_argmax()
    wall = time.perf_counter() - t0
    return dict(ctx=int(ctx), tokens=n, wall_s=round(wall, 4), tok_s=round(n / wall, 2),
                ms_per_tok=round(wall / n * 1000.0, 3), final_pos=int(eng.pos.item()),
                peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default='k0,vram,64k,live,prefill')
    ap.add_argument('--prefill-lens', default='2048')
    ap.add_argument('--reset', action='store_true')
    args = ap.parse_args()
    out = C.RES / 'step3_engine_bench138.jsonl'
    if args.reset and out.exists():
        out.unlink()
    tok = C.load_tok()
    parts = set(args.parts.split(','))
    if 'vram' in parts:
        eng = make_engine(2304, 'bf16')
        r = bench_decode(eng, 2048, n=128, warm=32)
        r['kind'] = 'engine_k0_bench138'; r['kv_dtype'] = 'bf16'; r['vram_case'] = 'ctx2K_bf16'
        r['weights_alloc_gib'] = round(torch.cuda.memory_allocated() / 2**30, 4)
        C.append(out, r)
        print('[bench138] K0 ctx2048 bf16', r['tok_s'], 'peak', r['peak_reserved_gib'], flush=True)
        del eng; gc.collect(); torch.cuda.empty_cache()
    if 'k0' in parts:
        eng = make_engine(8448, 'bf16')
        for ctx in (128, 2048, 8192):
            r = bench_decode(eng, ctx, n=128, warm=32)
            r['kind'] = 'engine_k0_bench138'; r['kv_dtype'] = 'bf16'; r['vram_case'] = f'ctx{ctx}_bf16'
            r['repeat'] = 'probe_zero_kv'
            C.append(out, r)
            print(f'[bench138] K0 ctx{ctx} bf16', r['tok_s'], 'tok/s peak', r['peak_reserved_gib'], flush=True)
        del eng; gc.collect(); torch.cuda.empty_cache()
    if 'live' in parts:
        base = tok('The quick brown fox jumps over the lazy dog while a precise engineering benchmark '
                   'records every token latency across the long formatted prompt stream. ',
                   add_special_tokens=False)['input_ids']
        ids = [int(x) for x in base]
        while len(ids) < 128:
            ids = ids + ids
        ids = ids[:128]
        eng = make_engine(512, 'bf16', embed_host=True)
        torch.cuda.synchronize(); tp = time.perf_counter()
        logits_last, _ = eng.prefill_layer_major(ids, capture_taps=False)
        torch.cuda.synchronize(); pre_s = time.perf_counter() - tp
        cur = int(logits_last.argmax().item())
        for _ in range(16):
            eng.step(cur, use_graph=True); cur = eng.get_argmax()
        t0 = time.perf_counter()
        n = 128
        for _ in range(n):
            eng.step(cur, use_graph=True); cur = eng.get_argmax()
        torch.cuda.synchronize(); wall = time.perf_counter() - t0
        r = dict(kind='engine_live_k0_bench138', ctx=len(ids), prompt_tokens=len(ids), tokens=n,
                 prefill_s=round(pre_s, 2), wall_s=round(wall, 4), tok_s=round(n / wall, 2),
                 ms_per_tok=round(wall / n * 1000.0, 3), kv_dtype='bf16',
                 path='layer_major_bf16_prefill + single-row hipGraph decode',
                 peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                 peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4))
        C.append(out, r)
        print('[bench138] live K0 ctx128', r['tok_s'], 'tok/s prefill', r['prefill_s'], 's peak', r['peak_reserved_gib'], flush=True)
        del eng; gc.collect(); torch.cuda.empty_cache()
    if '64k' in parts:
        eng = make_engine(65536, 'int4')
        eng.pos.fill_(65535)
        torch.cuda.synchronize()
        eng.pre_step(200000); eng.graph.replay(); torch.cuda.synchronize()
        r = dict(kind='engine_vram138', case='64k_int4', max_ctx=65536, kv_dtype='int4',
                 pos_after=int(eng.pos.item()),
                 alloc_gib=round(torch.cuda.memory_allocated() / 2**30, 4),
                 reserved_gib=round(torch.cuda.memory_reserved() / 2**30, 4),
                 peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                 peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4),
                 budget_gib=14.8)
        r['pass'] = bool(r['peak_reserved_gib'] <= 14.8)
        C.append(out, r)
        print('[bench138] 64K int4 VRAM', r['peak_reserved_gib'], 'pass', r['pass'], flush=True)
        del eng; gc.collect(); torch.cuda.empty_cache()
    if 'prefill' in parts:
        lens = [int(x) for x in args.prefill_lens.split(',')]
        # sequential decode-prefill (honest: not a separate BF16 chunked prefill)
        base = tok('The quick brown fox jumps over the lazy dog while noting technical details. ',
                   add_special_tokens=False)['input_ids']
        filler = (base * ((max(lens) // max(1, len(base))) + 4))[:max(lens)]
        for L in lens:
            eng = make_engine(max(L + 256, 512), 'bf16', embed_host=True)
            ids = [int(x) for x in filler[:L]]
            torch.cuda.synchronize(); t0 = time.perf_counter()
            cur = eng.prefill(ids)
            torch.cuda.synchronize(); wall = time.perf_counter() - t0
            r = dict(kind='engine_prefill138', ctx=L, tokens=L, wall_s=round(wall, 3),
                     tok_s=round(L / wall, 2), path='sequential_decode_prefill',
                     peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                     peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4))
            C.append(out, r)
            print('[bench138] prefill', L, r['tok_s'], 'tok/s', flush=True)
            del eng; gc.collect(); torch.cuda.empty_cache()
    print('ENGINE BENCH138 DONE', flush=True)


if __name__ == '__main__':
    main()
