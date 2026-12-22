"""exp142 final K0 GPU breakdown (profiler categories at ctx128/2048/8192) -> results jsonl."""
from __future__ import annotations
import os, sys, json, re, collections, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt142/scripts')]
import torch, numpy as np
import common142 as C
os.environ['WELQ_MUSE_WMMA_BUILD_DIR'] = str(C.WORK / 'wmma_build')
@torch.no_grad()
def main():
    torch.set_grad_enabled(False)
    from welq.engine.muse_engine import MuseEngine
    from torch.profiler import profile, ProfilerActivity
    out = C.RES / 'step4_profile_final142.jsonl'
    if out.exists(): out.unlink()
    eng = MuseEngine(str(C.CKPT), max_ctx=8448, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD), embed_host=True)
    for lay in eng.layers: lay['kc'].zero_(); lay['vc'].zero_(); lay['ks'].zero_(); lay['vs'].zero_()
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    for _ in range(80): eng.graph.replay()
    torch.cuda.synchronize()
    for ctx in (128, 2048, 8192):
        eng.pos.fill_(ctx); eng.tok.fill_(200000)
        for _ in range(3): eng.graph.replay()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(5): eng.graph.replay()
            torch.cuda.synchronize()
        agg = collections.defaultdict(float)
        for ev in prof.key_averages():
            us = getattr(ev, 'self_device_time_total', getattr(ev, 'self_cuda_time_total', 0.0)) or 0.0
            agg[ev.key] += us / 5.0
        total = sum(agg.values())
        rec = dict(kind='profile_final_k0142', ctx=ctx, total_kernel_ms=round(total/1000.0, 4))
        # categories
        for nm, us in agg.items():
            ms = us / 1000.0
            if 'dense_lds64_row_kernel' in nm or 'dense_lds64_dual_kernel' in nm: rec['dense_direct_ms'] = rec.get('dense_direct_ms',0)+ms
            elif 'dense_col256_frac_kernel' in nm: rec['dense_frac_ms'] = rec.get('dense_frac_ms',0)+ms
            elif 'dense_col256_kernel' in nm: rec['dense_4p0_ms'] = rec.get('dense_4p0_ms',0)+ms
            elif 'epi_kernel' in nm or 'dense_epilogue_kernel' in nm: rec['epilogue_ms'] = rec.get('epilogue_ms',0)+ms
            elif 'lmhead_v2' in nm: rec['lmhead_ms'] = rec.get('lmhead_ms',0)+ms
            elif 'muse_attn_wmma_split' in nm: rec['attn_split_ms'] = rec.get('attn_split_ms',0)+ms
            elif 'muse_attn_wmma_combine' in nm: rec['attn_combine_ms'] = rec.get('attn_combine_ms',0)+ms
            elif 'muse_attn_wmma_qprep' in nm: rec['attn_qprep_ms'] = rec.get('attn_qprep_ms',0)+ms
            elif 'norm' in nm or 'had' in nm or 'silu' in nm or 'postnorm' in nm or 'vec_add' in nm: rec['norms_post_ms'] = rec.get('norms_post_ms',0)+ms
            elif 'kv_write' in nm: rec['kv_write_ms'] = rec.get('kv_write_ms',0)+ms
        for k in list(rec):
            if k.endswith('_ms'): rec[k] = round(rec[k], 4)
        rec['top_kernels'] = [dict(name=k[:120], ms=round(v/1000.0,4)) for k,v in sorted(agg.items(), key=lambda x:-x[1])[:12]]
        C.append(out, rec)
    print('FINAL PROFILE142 DONE', flush=True)
if __name__ == '__main__': main()
