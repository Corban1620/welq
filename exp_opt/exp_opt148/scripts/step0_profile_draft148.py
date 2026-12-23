from __future__ import annotations
import os,sys,json,time,re,collections
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt148/scripts')]
import numpy as np,torch
import common148 as C
from torch.profiler import profile,ProfilerActivity
@torch.no_grad()
def main():
    out=C.RES/'step0_profile_draft148.jsonl'; dev=torch.device('cuda:0'); torch.set_grad_enabled(False)
    from welq.engine.muse_engine import MuseEngine
    from welq.engine.muse_dflash2 import MuseDFlash2
    eng=MuseEngine(str(C.CKPT),max_ctx=4096,kv_dtype='bf16',verbose=False,build_dir=str(C.MUSE_BUILD),
                   gemv_build_root=str(C.GEMV_BUILD),embed_host=True,capture_taps=True)
    for lay in eng.layers: lay['kc'].zero_();lay['vc'].zero_();lay['ks'].zero_();lay['vs'].zero_()
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    df=MuseDFlash2(eng,assistant_path=str(C.ASSIST),build_dir=str(C.VBUILD),verbose=False)
    e0=torch.cuda.Event(True); e1=torch.cuda.Event(True)
    for ctx in (128,2048):
        for lay in eng.layers: lay['kc'].zero_();lay['vc'].zero_();lay['ks'].zero_();lay['vs'].zero_()
        for lay in df.layers: lay['ctx_k'].zero_();lay['ctx_v'].zero_()
        win=df.window; df.ctx_pos.fill_(-10**9); positions=torch.arange(max(0,ctx-win),ctx,dtype=torch.long,device=dev)
        df.ctx_pos.index_copy_(0,torch.remainder(positions,win),positions); df.pos=ctx; df.taps_count=ctx
        pending=200000
        for _ in range(3): d,conf=df.draft(pending,ctx)
        torch.cuda.synchronize(); w=[]; gs=[]
        for _ in range(15):
            t0=time.perf_counter(); d,conf=df.draft(pending,ctx); w.append((time.perf_counter()-t0)*1e3)
            e0.record(); d,conf=df.draft(pending,ctx); e1.record(); torch.cuda.synchronize(); gs.append(e0.elapsed_time(e1))
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            df.draft(pending,ctx); torch.cuda.synchronize()
        cats=collections.defaultdict(float); kern=collections.defaultdict(float)
        for ev in prof.key_averages():
            nm=ev.key; ms=(getattr(ev,'self_device_time_total',getattr(ev,'self_cuda_time_total',0.0)) or 0.0)/1e3
            if ms<=0: continue
            if 'dense_' in nm: cats['dense_mr']+=ms; kern[nm]+=ms
            elif 'muse_lmhead' in nm: cats['draft_lmhead']+=ms; kern[nm]+=ms
            elif 'muse_selector_walk' in nm: cats['selector_walk']+=ms; kern[nm]+=ms
            else: cats['torch_ops_attn_conv']+=ms; kern[nm]+=ms
        C.append(out,dict(kind='profile_draft_142',ctx=ctx,draft_wall_ms=round(float(np.median(w)),3),
                          draft_gpu_ms=round(float(np.median(gs)),3),
                          cats={k:round(v,4) for k,v in sorted(cats.items())}))
        for k,v in sorted(kern.items(),key=lambda kv:-kv[1])[:15]:
            C.append(out,dict(kind='profile_draft_kernel_142',ctx=ctx,name=k[:180],ms=round(v,4)))
        print('[prof142] DRAFT',ctx,np.median(w),np.median(gs),dict((k,round(v,2)) for k,v in cats.items()),flush=True)
        for k,v in sorted(kern.items(),key=lambda kv:-kv[1])[:10]: print(' ',round(v,3),k[:110])
    print('PROFILE_DFLASH142 DONE',flush=True)
if __name__=='__main__': main()
