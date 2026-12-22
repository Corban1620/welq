"""exp142 draft-only benchmark: fresh Muse engine (max_ctx=2048) with frozen DFlash-2 assistant."""
from __future__ import annotations
import os, sys, time, json
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt142/scripts')]
import numpy as np, torch
import common142 as C
os.environ['WELQ_MUSE_WMMA_BUILD_DIR'] = str(C.WORK / 'wmma_build')
@torch.no_grad()
def main():
    torch.set_grad_enabled(False); dev = torch.device('cuda:0')
    from welq.engine.muse_engine import MuseEngine
    from welq.engine.muse_dflash2 import MuseDFlash2
    out = C.RES / 'bench_full142_final.jsonl'
    rr = [json.loads(l) for l in open(out) if l.strip()] if out.exists() else []
    rr = [r for r in rr if r.get('kind') != 'bench_draft_142']
    with open(out,'w') as f:
        for r in rr: f.write(json.dumps(r,sort_keys=True)+'\n')
    eng = MuseEngine(str(C.CKPT), max_ctx=2048, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD), embed_host=True, capture_taps=True)
    for lay in eng.layers: lay['kc'].zero_(); lay['vc'].zero_(); lay['ks'].zero_(); lay['vs'].zero_()
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    df = MuseDFlash2(eng, assistant_path=str(C.ASSIST), build_dir=str(C.VBUILD), verbose=False)
    for ctx in (128, 2048):
        for lay in eng.layers: lay['kc'].zero_(); lay['vc'].zero_(); lay['ks'].zero_(); lay['vs'].zero_()
        for lay in df.layers: lay['ctx_k'].zero_(); lay['ctx_v'].zero_()
        win = df.window; df.ctx_pos.fill_(-10**9)
        positions = torch.arange(max(0, ctx - win), ctx, dtype=torch.long, device=dev)
        df.ctx_pos.index_copy_(0, torch.remainder(positions, win), positions)
        df.pos = ctx; df.taps_count = ctx
        for _ in range(3): d, c = df.draft(200000, ctx)
        torch.cuda.synchronize()
        s = torch.cuda.Event(True); e = torch.cuda.Event(True); n = 40
        t0 = time.perf_counter(); s.record()
        for _ in range(n): d, c = df.draft(200000, ctx)
        e.record(); torch.cuda.synchronize(); dt = (time.perf_counter() - t0) * 1000 / n; g = s.elapsed_time(e) / n
        rec = dict(kind='bench_draft_142', tag='final', ctx=ctx, gpu_ms=round(g,4), wall_ms=round(dt,4),
                   draft_ids=d, c0=round(float(c[0]),6))
        C.append(out, rec)
        print('[draft]', ctx, 'gpu', round(g,3), 'wall', round(dt,3), flush=True)
if __name__ == '__main__': main()
