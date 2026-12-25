"""exp150: frozen exp_opt138 WELQ 2.5bpw K=0 regression vs exp138b baseline (<=1%)."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import torch
import common150 as C
from welq.engine.muse_engine import MuseEngine

BASE = {128: 41.03, 2048: 39.06, 8192: 37.64}


@torch.no_grad()
def main():
    out = C.RES / 'step4_regression150.jsonl'
    if out.exists(): out.unlink()
    eng = MuseEngine(str(C.FROZEN138), max_ctx=8448, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD),
                     embed_host=True, capture_taps=False, mr_build_dir=str(C.MR_BUILD),
                     viterbi_build_dir=str(C.VBUILD), wmma_build_dir=str(C.WH))
    for lay in eng.layers:
        lay['kc'].zero_(); lay['vc'].zero_(); lay['ks'].zero_(); lay['vs'].zero_()
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    torch.cuda.reset_peak_memory_stats()
    all_ok = True
    for ctx in (128, 2048, 8192):
        eng.pos.fill_(ctx); eng.tok.fill_(200000)
        t0 = time.time()
        while time.time() - t0 < 1.5:
            eng.graph.replay()
        torch.cuda.synchronize()
        eng.pos.fill_(ctx); eng.tok.fill_(200000)
        tokv = 200000
        for _ in range(32):
            eng.pre_step(tokv); eng.graph.replay(); tokv = eng.get_argmax()
        eng.pos.fill_(ctx); tokv = 200000
        t0 = time.perf_counter(); n = 128
        for _ in range(n):
            eng.pre_step(tokv); eng.graph.replay(); tokv = eng.get_argmax()
        wall = time.perf_counter() - t0
        tok_s = n / wall
        base = BASE[ctx]
        reg = 100.0 * (base - tok_s) / base
        ok = bool(reg <= 1.0)
        all_ok = all_ok and ok
        rec = dict(kind='regression150', ckpt='frozen_138_2.5bpw', ctx=ctx, tokens=n,
                   wall_s=round(wall, 4), tok_s=round(tok_s, 2), baseline_tok_s=base,
                   regression_pct=round(reg, 3), pass_le_1pct=ok,
                   peak_alloc_gib=round(torch.cuda.max_memory_allocated()/2**30, 4),
                   peak_reserved_gib=round(torch.cuda.max_memory_reserved()/2**30, 4))
        C.append(out, rec)
        print(f'[regression150] ctx {ctx}: {tok_s:.2f} vs {base:.2f} tok/s reg {reg:.3f}% pass {ok}', flush=True)
    C.append(out, dict(kind='regression_summary150', all_pass=all_ok, max_regression_pct=max(
        r['regression_pct'] for r in C.rows(out) if r.get('kind') == 'regression150')))
    if not all_ok: raise SystemExit(1)


if __name__ == '__main__':
    main()
