"""exp140 Step 3: native engine K=0 decode speed/VRAM + pure-BF16 prefill benchmarks."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt164/scripts')]
import numpy as np, torch
import common164 as C
from welq.engine.nemotron_engine import NemotronEngine
from welq.engine.nemotron_prefill import prefill_forward


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--parts', default='k0,prefill'); ap.add_argument('--tier', choices=list(C.TIERS), required=True)
    args = ap.parse_args(); tier = args.tier; ckpt = C.CKPT[tier]
    out = C.RES / f'step3_engine_bench164_{tier}.jsonl'
    if out.exists(): out.unlink()
    parts = set(args.parts.split(','))
    tok = C.load_tok()
    if 'k0' in parts:
        eng = NemotronEngine(str(ckpt), max_ctx=33280, verbose=False, build_dir=str(C.VBUILD), kernel_build_dir=str(C.NEMO_BUILD))
        eng.capture_graph(); eng.reset_state()
        torch.cuda.reset_peak_memory_stats()
        for ctx in (128, 2048, 8192, 16384, 24576, 32768):
            eng.reset_state(); eng.pos = ctx; eng.pos_buf[0] = ctx; eng.tok_buf[0] = 1784
            t0 = time.time()
            while time.time() - t0 < 1.5:
                eng.step(1784, use_graph=True)
            torch.cuda.synchronize()
            eng.reset_state(); eng.pos = ctx; eng.pos_buf[0] = ctx; tokv = 1784
            for _ in range(32):
                eng.step(tokv, use_graph=True); tokv = eng.get_argmax()
            eng.reset_state(); eng.pos = ctx; eng.pos_buf[0] = ctx; tokv = 1784
            torch.cuda.synchronize(); t0 = time.perf_counter(); n = 128
            for _ in range(n):
                eng.step(tokv, use_graph=True); tokv = eng.get_argmax()
            torch.cuda.synchronize(); wall = time.perf_counter() - t0
            rec = dict(kind='speed_k0_164', tier=tier, ctx=ctx, tokens=n, wall_s=round(wall, 4),
                       tok_s=round(n / wall, 2), ms_per_tok=round(wall / n * 1000.0, 3),
                       kv_dtype='fp32', peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                       peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4),
                       load_s=round(eng.load_s, 2))
            C.append(out, rec); print('[bench164] K0 ctx', ctx, rec['tok_s'], 'tok/s peak', rec['peak_reserved_gib'], flush=True)
        del eng; gc.collect(); torch.cuda.empty_cache()
    if 'prefill' in parts:
        base = [int(x) for x in tok('The quick brown fox jumps over the lazy dog while noting technical details. ',
                                    add_special_tokens=False)['input_ids']]
        filler = (base * (8448 // len(base) + 2))[:8448]
        eng = NemotronEngine(str(ckpt), max_ctx=33280, verbose=False, build_dir=str(C.VBUILD), kernel_build_dir=str(C.NEMO_BUILD))
        eng.capture_graph(); eng.reset_state()
        # warm lazy BLAS/SDPA kernels before timing (matches step0_prefill warm parity path)
        prefill_forward(eng, filler[:256], write_state=False, return_logits=False)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for T in (2048, 8192):
            eng.reset_state(); torch.cuda.synchronize(); t0 = time.perf_counter()
            prefill_forward(eng, filler[:T], write_state=False, return_logits=False)
            torch.cuda.synchronize(); wall = time.perf_counter() - t0
            rec = dict(kind='speed_prefill_164', tier=tier, tokens=T, wall_s=round(wall, 4),
                       tok_s=round(T / wall, 2), path='pure-BF16 layer-major dequant+chunked attention',
                       pass_speed=bool(T / wall >= (2100.0 if T == 2048 else 3000.0)), target_tok_s=(2100.0 if T == 2048 else 3000.0),
                       peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                       peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4))
            C.append(out, rec); print('[bench164] prefill', T, rec['tok_s'], 'tok/s peak', rec['peak_reserved_gib'], flush=True)
            gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
