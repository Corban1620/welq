"""exp142 Step 1: exact ms breakdown of current Muse-Glimmer engine bottlenecks (pre-optimization profile)."""
from __future__ import annotations
import os, sys, json, time, re, math, argparse, collections
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt148/scripts')]
import numpy as np, torch
import common148 as C
from torch.profiler import profile, ProfilerActivity

def ev_ms(fn, n=10, warm=2):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); e0=torch.cuda.Event(True); e1=torch.cuda.Event(True)
    e0.record()
    for _ in range(n): fn()
    e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1)/n

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default=str(C.RES/'step0_profile148.jsonl')); args=ap.parse_args()
    out=Path(args.out)
    if out.exists(): out.unlink()
    dev=torch.device('cuda:0'); torch.set_grad_enabled(False)
    from welq.engine.muse_engine import MuseEngine
    from welq.engine.muse_dflash2 import MuseDFlash2
    eng=MuseEngine(str(C.CKPT),max_ctx=8448,kv_dtype='bf16',verbose=False,
                   build_dir=str(C.MUSE_BUILD),gemv_build_root=str(C.GEMV_BUILD),embed_host=True,capture_taps=True)
    for lay in eng.layers:
        lay['kc'].zero_(); lay['vc'].zero_(); lay['ks'].zero_(); lay['vs'].zero_()
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    # ---- K=0 graph timing & profiler breakdown ----
    for ctx in (128,2048,8192):
        eng.pos.fill_(ctx); eng.tok.fill_(200000)
        for _ in range(5): eng.graph.replay()
        torch.cuda.synchronize()
        g=ev_ms(lambda: eng.graph.replay(), n=20, warm=0)
        # live wall with pre_step+replay+argmax
        tw=[]
        for _ in range(12):
            eng.pos.fill_(ctx); t0=time.perf_counter(); eng.pre_step(200000); eng.graph.replay(); int(eng.get_argmax()); tw.append((time.perf_counter()-t0)*1e3)
        wall=float(np.median(tw))
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            eng.pos.fill_(ctx); eng.graph.replay(); torch.cuda.synchronize()
        cats=collections.defaultdict(float); kern={}
        for ev in prof.key_averages():
            nm=ev.key; us=getattr(ev,'self_device_time_total',getattr(ev,'self_cuda_time_total',0.0)) or 0.0
            ms=us/1e3
            if ms<=0: continue
            if 'dense_lds64_row_kernel' in nm or 'dense_col256_' in nm or 'dense_lut4k' in nm:
                m=re.search(r'dense_(?:lds64_row|col256|col256_frac|lut4k_row)_kernel<([^>]*)>',nm)
                tag=m.group(1).replace(' ','') if m else nm[:40]
                cats['dense:'+tag]+=ms; kern[nm]=ms
            elif 'dense_epilogue' in nm or 'dense_lds64_epi' in nm: cats['dense_epilogue']+=ms
            elif ('muse_lmhead_int6_v2' in nm or 'muse_lmhead_v2' in nm): cats['lmhead']+=ms
            elif ('muse_attn_split_kernel' in nm or 'muse_attn_wmma_split' in nm): cats['attn_split']+=ms
            elif ('muse_attn_combine_kernel' in nm or 'muse_attn_wmma_combine' in nm): cats['attn_combine']+=ms
            elif 'muse_kv_write' in nm: cats['kv_write']+=ms
            elif any(x in nm for x in ('muse_norm_had512','muse_had2048','muse_silu_had512','muse_postnorm','muse_rmsnorm','muse_silu_mul','muse_vec_add','tanh','copy_','mul_','div_')): cats['norm_had_silu_post']+=ms
            else: cats['other']+=ms
        rec=dict(kind='profile_k0_148',ctx=ctx,graph_ms=round(g,4),wall_ms=round(wall,4),
                 tok_s_graph=round(1000/g,2),tok_s_live=round(1000/wall,2),
                 dense_ms=round(sum(v for k,v in cats.items() if k.startswith('dense') and k!='dense_epilogue'),4),
                 dense_epi_ms=round(cats.get('dense_epilogue',0),4),
                 lmhead_ms=round(cats.get('lmhead',0),4),attn_split_ms=round(cats.get('attn_split',0),4),
                 attn_combine_ms=round(cats.get('attn_combine',0),4),
                 norms_had_silu_ms=round(cats.get('norm_had_silu_post',0),4),
                 kv_write_ms=round(cats.get('kv_write',0),4),
                 cats={k:round(v,4) for k,v in sorted(cats.items())})
        C.append(out,rec); print('[prof142] K0',ctx,g,wall,flush=True)
        for k,v in sorted(kern.items(),key=lambda kv:-kv[1])[:12]:
            C.append(out,dict(kind='profile_k0_kernel_148',ctx=ctx,name=k[:180],ms=round(v,4)))
    # ---- K=0 detailed per projection/rate event timing ----
    # build list of (layer,name,mat) unique groups; time each with events using existing xrot buffers
    groups=collections.defaultdict(list)
    for lay in eng.layers:
        for nm,dm in lay['mat'].items():
            groups[(nm,float(dm['bpw']),dm['M'],dm['N'])].append(dm)
    xrot=torch.randn(max(19968,6656),dtype=torch.float32,device=dev)
    for (nm,rate,M,N),dms in sorted(groups.items()):
        dm=dms[0]; outbuf=torch.empty(M,dtype=torch.float32,device=dev)
        # use actual buffer mapping if available
        buf={'q':eng.b_q,'k':eng.b_k,'v':eng.b_v,'agate':eng.b_gate,'o':eng.b_o,'mgate':eng.b_mg,'mup':eng.b_mu,'mdown':eng.b_md}[nm]
        t=ev_ms(lambda: eng._linear(xrot[:N],dm,buf),n=20,warm=2)
        wb=dm['packed'].numel()*dm['packed'].element_size() if torch.is_tensor(dm['packed']) else 0
        C.append(out,dict(kind='profile_k0_matrix_148',name=nm,rate=rate,M=M,N=N,count=len(dms),bytes_per=int(wb),
                          us_per_call=round(t*1000,2),ms_total=round(t*len(dms),4),
                          gb_s=round(wb/t/1e6,1),direct=bool(dm.get('direct')),splitk=dm['sk'],grid=dm['grid']))
    # standalone attention local/global at each ctx
    e0=torch.cuda.Event(True); e1=torch.cuda.Event(True); pos_t=torch.tensor([0],dtype=torch.int32,device=dev)
    for ctx in (128,2048,8192):
        tm={'local':0.0,'global':0.0}; cnt={'local':0,'global':0}
        pos_t.fill_(ctx-1)
        for lay in eng.layers:
            kh='local' if lay['local'] else 'global'; loc=1 if lay['local'] else 0
            def go():
                eng.ext.muse_attn_split(eng.b_q,eng.b_gate,lay['kc'],lay['vc'],lay['ks'],lay['vs'],
                    eng.inv_freq,eng.b_attn,eng.attn_pacc,eng.attn_pml,pos_t,loc,0,eng.cfg.rms_norm_eps,eng.cfg.qk_scale_factor)
            t=ev_ms(go,n=10,warm=2); tm[kh]+=t; cnt[kh]+=1
        C.append(out,dict(kind='profile_k0_attn_148',ctx=ctx,local_ms=round(tm['local'],4),global_ms=round(tm['global'],4),
                          local_count=cnt['local'],global_count=cnt['global'],total_ms=round(tm['local']+tm['global'],4)))
    # ---- MR8 verify ctx128 vs 2048 ----
    eng.ensure_mr(); eng.capture_mr_graphs((8,)); torch.cuda.synchronize()
    for ctx in (128,2048):
        eng.mr_pos.fill_(0); eng.mr_pos_val=0
        eng._mr_pos_cpu[0]=ctx-1; eng.mr_pos.copy_(eng._mr_pos_cpu)
        g=ev_ms(lambda: eng.mr_graphs[8].replay(),n=15,warm=2)
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            eng.mr_graphs[8].replay(); torch.cuda.synchronize()
        cats=collections.defaultdict(float); kern=collections.defaultdict(float)
        for ev in prof.key_averages():
            nm=ev.key; ms=(getattr(ev,'self_device_time_total',getattr(ev,'self_cuda_time_total',0.0)) or 0.0)/1e3
            if ms<=0: continue
            if 'dense_' in nm:
                m=re.search(r'dense_([a-z0-9_]+?)(?:_kernel)?<',nm)
                cats['dense']+=ms; kern[nm]+=ms
            elif 'muse_attn_mr_split' in nm: cats['attn_mr_split']+=ms
            elif 'muse_attn_mr_combine' in nm: cats['attn_mr_combine']+=ms
            elif 'muse_lmhead' in nm: cats['lmhead']+=ms
            elif 'muse_' in nm: cats['muse_other']+=ms
            else: cats['other']+=ms
        C.append(out,dict(kind='profile_mr8_148',ctx=ctx,gpu_ms=round(g,4),cats={k:round(v,4) for k,v in sorted(cats.items())}))
        for k,v in sorted(kern.items(),key=lambda kv:-kv[1])[:8]:
            C.append(out,dict(kind='profile_mr8_kernel_148',ctx=ctx,name=k[:180],ms=round(v,4)))
        print('[prof142] MR8',ctx,g,dict((k,round(v,2)) for k,v in cats.items()),flush=True)
    # ---- DFlash draft context/draft breakdown ----
    df=MuseDFlash2(eng,assistant_path=str(C.ASSIST),build_dir=str(C.VBUILD),verbose=False)
    for ctx in (128,2048):
        for lay in eng.layers:
            lay['kc'].zero_(); lay['vc'].zero_(); lay['ks'].zero_(); lay['vs'].zero_()
        for lay in df.layers: lay['ctx_k'].zero_(); lay['ctx_v'].zero_()
        win=df.window; df.ctx_pos.fill_(-10**9); positions=torch.arange(max(0,ctx-win),ctx,dtype=torch.long,device=dev)
        df.ctx_pos.index_copy_(0,torch.remainder(positions,win),positions); df.pos=ctx; df.taps_count=ctx
        pending=200000
        d,conf=df.draft(pending,ctx); torch.cuda.synchronize()
        w=[]; gs=[]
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
            else:
                cats['torch_ops_attn_conv']+=ms; kern[nm]+=ms
        C.append(out,dict(kind='profile_draft_148',ctx=ctx,draft_wall_ms=round(float(np.median(w)),3),
                          draft_gpu_ms=round(float(np.median(gs)),3),
                          cats={k:round(v,4) for k,v in sorted(cats.items())}))
        for k,v in sorted(kern.items(),key=lambda kv:-kv[1])[:12]:
            C.append(out,dict(kind='profile_draft_kernel_148',ctx=ctx,name=k[:180],ms=round(v,4)))
        print('[prof142] DRAFT',ctx,np.median(w),np.median(gs),dict((k,round(v,2)) for k,v in cats.items()),flush=True)
    print('STEP1_PROFILE142 DONE',flush=True)
if __name__=='__main__': main()
