"""exp109 Step2: Col256-Par-v5 (V2-L14-2DLUTH-Strat / V4-L15-KMeans4D) parity + cold-cache SK/W sweep + best-SK HIP-graph."""
import sys,os,json,time,gc,torch,shutil,statistics
sys.path[:0]=['../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from packed85 import decode_U85
from packed75 import signs
from trellis103 import decode_tiles
from kernel106 import to_par
from codebooks109 import build_luts, make_emit
from pathlib import Path
WORK=Path('../exp_opt109/work'); RES=Path('../exp_opt109/results')
DEV='cuda:0'
def median(v):
    v=sorted(v); return v[len(v)//2]
def bench_batched(make_call,copies,iters=30,warm=3):
    fn=[None]*len(copies)
    for w in range(warm): make_call(copies[w%len(copies)])()
    torch.cuda.synchronize()
    s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
    s.record()
    for it in range(iters): make_call(copies[it%len(copies)])()
    e.record(); e.synchronize()
    return s.elapsed_time(e)*1000.0/iters
def main():
    t00=time.time()
    from torch.utils.cpp_extension import load
    shutil.rmtree(str(WORK/'extbuild109'),ignore_errors=True)
    ext=load(name='gemv109ext',sources=[str(Path('scripts/gemv109.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(WORK/'extbuild109'),verbose=False)
    print('ext109 loaded %.0fs'%(time.time()-t00),flush=True)
    lf=open(RES/'kernel109.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    luts=build_luts()
    # LUT tensors
    lut2d_strat=luts['lut2d_strat'].astype(np.float16)  # [4096,2]
    lut2d_t=torch.from_numpy(np.ascontiguousarray(lut2d_strat).view(np.uint32).reshape(-1).copy()).to(DEV)
    lut4d_km=luts['lut4d_km'].astype(np.float16)  # [2048,4]
    u32=np.ascontiguousarray(lut4d_km).view(np.uint32).reshape(2048,2)
    u64=(u32[:,0].astype(np.uint64)|(u32[:,1].astype(np.uint64)<<32))
    lut4d_t=torch.from_numpy(u64.copy()).to(DEV)
    emptyu=torch.empty(0,dtype=torch.uint32,device=DEV)
    empty64=torch.empty(0,dtype=torch.uint64,device=DEV)
    emit_strat,meta_strat,_=make_emit('V2-L14-2DLUTH-Strat')
    emit_km,meta_km,_=make_emit('V4-L15-KMeans4D')
    VARIANTS=[(20,'2DLUTH-Strat',meta_strat,lut2d_t,empty64,emit_strat),
              (21,'KMeans4D',meta_km,emptyu,lut4d_t,emit_km)]
    # --- pre-WHT verification & timing ---
    for N_ in (4096,12288):
        x=torch.randn(N_,device=DEV); din=torch.tensor(signs(N_),dtype=torch.float32,device=DEV)
        sv=torch.rand(N_,device=DEV)*1.5+0.25
        o2=torch.empty(N_,device=DEV); o3=torch.empty(N_,device=DEV); o4=torch.empty(N_,device=DEV)
        ext.launch_wht_pre2(x,din,sv,o2); ext.launch_wht_pre3(x,din,sv,o3); ext.launch_wht_pre4(x,din,sv,o4)
        torch.cuda.synchronize()
        md24=float((o2-o4).abs().max()); md34=float((o3-o4).abs().max())
        def bt(fn,iters=200):
            for _ in range(10): fn()
            torch.cuda.synchronize(); s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters): fn()
            e.record(); e.synchronize(); return s.elapsed_time(e)*1000.0/iters
        m2=bt(lambda: ext.launch_wht_pre2(x,din,sv,o2)); m3=bt(lambda: ext.launch_wht_pre3(x,din,sv,o3)); m4=bt(lambda: ext.launch_wht_pre4(x,din,sv,o4))
        log(dict(kind='whtpre',N=N_,pre2_us=round(m2,2),pre3_us=round(m3,2),pre4_us=round(m4,2),maxdiff_pre4_vs_pre2=md24,maxdiff_pre4_vs_pre3=md34))
    shapes=[('QKV',6144,4096),('O',4096,4096),('GateUp',24576,4096),('Down',4096,12288)]
    rng=np.random.default_rng(7)
    bestcfg={}  # (vname,shape)->dict
    par_ok={}   # (vname,shape,mode,sf)->bool
    for VAR,vname,meta,l2d_t,l4d_t,emit_np in VARIANTS:
        for sname,M,N in shapes:
            ntr=M//256
            words_np=rng.integers(0,1<<63,size=(ntr*N,8),dtype=np.int64)
            par_np=to_par(words_np.astype(np.uint64),ntr,N)
            pk=torch.from_numpy(par_np.copy()).to(DEV)
            din_t=torch.tensor(signs(N),dtype=torch.float32); dout_t=torch.tensor(signs(M),dtype=torch.float32)
            torch.manual_seed(7); x=torch.randn(N); xg=x.to(DEV)
            onesN=torch.ones(N,device=DEV); onesM=torch.ones(M,device=DEV)
            svec=torch.rand(N,device=DEV)*1.5+0.25
            xrot=torch.empty(N,device=DEV)
            din_g=din_t.to(DEV); dout_c=dout_t.to(DEV)
            ext.launch_wht_pre2(xg,din_g,onesN,xrot); torch.cuda.synchronize()
            P=decode_tiles(torch.from_numpy(words_np.copy()).to(DEV),emit_np,meta,ntr*N).reshape(ntr,N,256).permute(0,2,1).reshape(M,N)
            Wref=decode_U85(P,onesM,svec,onesN,din_g,dout_c,4096,128)
            y_ref=(Wref@xg).float().cpu()
            # --- parity across SF x MODE x LDS ---
            for MODE in (0,1,2):
                for SF in (0,2):
                    for LDS in (0,1):
                        yout=torch.empty(M,device=DEV)
                        ext.launch_colpar5(pk,onesM,xrot,svec,dout_c,yout,VAR,8,1,SF,MODE,LDS,M,N,l2d_t,l4d_t); torch.cuda.synchronize()
                        yk=yout.cpu()
                        cos=float((yk@y_ref)/(yk.norm()*y_ref.norm())); rel=float((yk-y_ref).norm()/y_ref.norm()); mxd=float((yk-y_ref).abs().max())
                        is_ok=bool(cos>=0.999999 and rel<=2e-4)
                        par_ok[(vname,sname,MODE,SF)]=is_ok
                        log(dict(kind='parity',variant=vname,shape=sname,mode=MODE,sf=SF,lds=LDS,cos=cos,rel_L2=rel,maxdiff=mxd,pass_=is_ok))
            pbytes=int(par_np.size*4)
            nc=max(2,int(90e6//max(pbytes,1))+1)
            copies=[pk.clone() for _ in range(nc)]
            del P,Wref; gc.collect(); torch.cuda.empty_cache()
            ybuf=torch.empty(M,device=DEV)
            # prealloc partials for max SK=32 -> 32*M floats = 0.5MB (M=4096) or 3MB (M=24576)
            partials=torch.empty((32,M),dtype=torch.float32,device=DEV)
            # --- sweep: MODE in {0,2}; SF {0,2}; LDS {0,1}; W {2,4,8}; SK {1,2,4,8,16,32} ---
            cfgs=[]
            for MODE in (0,2):
                for SF in (0,2):
                    if not par_ok.get((vname,sname,MODE,SF),False): continue
                    for LDS in (0,1):
                        for W in (2,4,8):
                            for SK in (1,2,4,8,16,32):
                                if W==2 and SK>8: continue
                                cfgs.append((MODE,SF,LDS,W,SK))
            # also MODE1 configs (best-effort; marked parity grade)
            for SF in (0,2):
                for LDS in (0,1):
                    cfgs.append((1,SF,LDS,8,4))
            for (MODE,SF,LDS,W,SK) in cfgs:
                if SK==1:
                    make_call=lambda cp,MODE=MODE,SF=SF,LDS=LDS,W=W,SK=SK: (lambda: ext.launch_colpar5(cp,onesM,xrot,svec,dout_c,ybuf,VAR,W,SK,SF,MODE,LDS,M,N,l2d_t,l4d_t))
                    us=bench_batched(make_call,copies,iters=25,warm=3)
                    epi_us=0.0; core_us=us
                else:
                    pp=partials[:SK]
                    make_call=lambda cp,MODE=MODE,SF=SF,LDS=LDS,W=W,SK=SK,pp=pp: (lambda: (ext.launch_colpar5(cp,onesM,xrot,svec,dout_c,pp,VAR,W,SK,SF,MODE,LDS,M,N,l2d_t,l4d_t), ext.launch_col256_epilogue2(pp,onesM,dout_c,ybuf,SK)))
                    us=bench_batched(make_call,copies,iters=25,warm=3)
                    # core alone and epilogue alone
                    core_us=bench_batched(lambda cp,MODE=MODE,SF=SF,LDS=LDS,W=W,SK=SK,pp=pp: (lambda: ext.launch_colpar5(cp,onesM,xrot,svec,dout_c,pp,VAR,W,SK,SF,MODE,LDS,M,N,l2d_t,l4d_t)),copies,iters=25,warm=3)
                    def epi_fn():
                        ext.launch_col256_epilogue2(pp,onesM,dout_c,ybuf,SK)
                    for _ in range(10): epi_fn()
                    torch.cuda.synchronize(); s1=torch.cuda.Event(enable_timing=True); e1=torch.cuda.Event(enable_timing=True)
                    s1.record()
                    for _ in range(100): epi_fn()
                    e1.record(); e1.synchronize(); epi_us=s1.elapsed_time(e1)*1000.0/100
                log(dict(kind='bench',variant=vname,shape=sname,mode=MODE,sf=SF,lds=LDS,W=W,SK=SK,table_us=round(us,2),core_us=round(core_us,2),epi_us=round(epi_us,2),eff_GBs=round(pbytes/(us*1e-6)/1e9,1)))
                if MODE in (0,2) and par_ok.get((vname,sname,MODE,SF),False):
                    key=(vname,sname)
                    if key not in bestcfg or us<bestcfg[key]['table_us']:
                        bestcfg[key]=dict(table_us=us,core_us=core_us,epi_us=epi_us,mode=MODE,sf=SF,lds=LDS,W=W,SK=SK,eff_GBs=round(pbytes/(us*1e-6)/1e9,1))
            # BF16 baseline for scale
            Wbf=torch.zeros(M,N,dtype=torch.bfloat16,device=DEV); xb=xg.to(torch.bfloat16)
            for _ in range(3): Wbf@xb
            torch.cuda.synchronize(); s1=torch.cuda.Event(enable_timing=True); e1=torch.cuda.Event(enable_timing=True)
            s1.record()
            for _ in range(20): Wbf@xb
            e1.record(); e1.synchronize()
            bf_us=s1.elapsed_time(e1)*1000.0/20
            if VAR==20: log(dict(kind='bench',variant='BF16',shape=sname,table_us=round(bf_us,2)))
            del pk,copies,partials,ybuf,Wbf,words_np,par_np; gc.collect(); torch.cuda.empty_cache()
            print(vname,sname,'done %.0fs'%(time.time()-t00),flush=True)
            for k,v in bestcfg.items():
                if k[0]==vname and k[1]==sname: log(dict(kind='bestcfg',variant=k[0],shape=k[1],**v))
    # --- fused totals from bestcfg + pre4 ---
    pre={r['N']:r['pre4_us'] for r in [json.loads(l) for l in open(RES/'kernel109.jsonl')] if r.get('kind')=='whtpre'}
    pre_ms=(108*pre.get(4096,0)+36*pre.get(12288,0))/1000
    for vname in ['2DLUTH-Strat','KMeans4D']:
        if all((vname,s) in bestcfg for s in ['QKV','O','GateUp','Down']):
            gemv_ms=sum(bestcfg[(vname,s)]['table_us'] for s in ['QKV','O','GateUp','Down'])*36/1000
            log(dict(kind='total',variant=vname,gemv_ms=round(gemv_ms,2),pre_ms=round(pre_ms,2),total_ms=round(gemv_ms+pre_ms,2),tok_s=round(1000/(gemv_ms+pre_ms),1)))
    # --- best-SK HIP-graph with rotating >=80MB pools, 4 pre-WHT per layer ---
    try:
        for VAR,vname,meta,l2d_t,l4d_t,emit_np in VARIANTS:
            cfgs={s: bestcfg[(vname,s)] for s in ['QKV','O','GateUp','Down']}
            pooled=[]
            for pool in range(2):
                packs={}
                mm=rng
                for nm,M,N in shapes:
                    ntr=M//256
                    words_np=mm.integers(0,1<<63,size=(ntr*N,8),dtype=np.int64)
                    par_np=to_par(words_np.astype(np.uint64),ntr,N)
                    packs[nm]=(torch.from_numpy(par_np.copy()).to(DEV),M,N)
                pooled.append(packs)
            ones={nm:torch.ones(M,device=DEV) for nm,M,N in shapes}
            doutM={nm:torch.tensor(signs(M),dtype=torch.float32,device=DEV) for nm,M,N in shapes}
            svec4096=torch.ones(4096,device=DEV); svec12288=torch.ones(12288,device=DEV)
            onesN4096=torch.ones(4096,device=DEV); onesN12288=torch.ones(12288,device=DEV)
            din4096=torch.tensor(signs(4096),dtype=torch.float32,device=DEV)
            din12288=torch.tensor(signs(12288),dtype=torch.float32,device=DEV)
            xa=torch.randn(4096,device=DEV); xb2=torch.randn(4096,device=DEV); xc=torch.randn(4096,device=DEV); xd=torch.randn(12288,device=DEV)
            xrot=torch.empty(4096,device=DEV); xrot12=torch.empty(12288,device=DEV)
            ybuf={s:torch.empty(M,device=DEV) for s,M,N in shapes}
            partials={s:torch.empty((cfgs[s]['SK'],M),dtype=torch.float32,device=DEV) for s,M,N in shapes}
            def run_proj(packs,nm,inp_t,xr,svec,su_t,N):
                M=packs[nm][1]; c=cfgs[nm]
                ext.launch_wht_pre4(inp_t, din4096 if N==4096 else din12288, onesN4096 if N==4096 else onesN12288, xr)
                if c['SK']==1:
                    ext.launch_colpar5(packs[nm][0],su_t,xr,svec,doutM[nm],ybuf[nm],VAR,c['W'],1,c['sf'],c['mode'],c['lds'],M,N,l2d_t,l4d_t)
                else:
                    ext.launch_colpar5(packs[nm][0],su_t,xr,svec,doutM[nm],partials[nm],VAR,c['W'],c['SK'],c['sf'],c['mode'],c['lds'],M,N,l2d_t,l4d_t)
                    ext.launch_col256_epilogue2(partials[nm],su_t,doutM[nm],ybuf[nm],c['SK'])
            def make_layer(packs):
                def layer():
                    run_proj(packs,'QKV',xa,xrot,svec4096,ones['QKV'],4096)
                    run_proj(packs,'O',xb2,xrot,svec4096,ones['O'],4096)
                    run_proj(packs,'GateUp',xc,xrot,svec4096,ones['GateUp'],4096)
                    run_proj(packs,'Down',xd,xrot12,svec12288,ones['Down'],12288)
                return layer
            # eager reference on pool0 for parity check of graph replay
            l0=make_layer(pooled[0]); l0(); torch.cuda.synchronize()
            yref={s:ybuf[s].clone() for s in ybuf}
            graphs=[]
            for pool in range(2):
                layer=make_layer(pooled[pool])
                for _ in range(3): layer()
                torch.cuda.synchronize()
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    layer()
                graphs.append(g)
            # replay graphs alternating pools; verify pool0 outputs match eager on pool0? graph0 captured pool0 layer -> replay once to compare with yref
            ybuf['Down'].zero_(); graphs[0].replay(); torch.cuda.synchronize()
            gdiff=float((ybuf['Down']-yref['Down']).abs().max())
            # time 20 replays alternating pools
            torch.cuda.synchronize(); s1=torch.cuda.Event(enable_timing=True); e1=torch.cuda.Event(enable_timing=True)
            s1.record()
            for it in range(20): graphs[it%2].replay()
            e1.record(); e1.synchronize()
            tot_ms=s1.elapsed_time(e1)/20; per_us=tot_ms*1000
            log(dict(kind='hipgraph',variant=vname,median_us_per_layer=round(per_us,1),ms36=round(tot_ms*36,2),tok_s=round(1000/(tot_ms*36),1),
                     graph_rel_maxdiff=gdiff,cfgs={s:{k:cfgs[s][k] for k in ('SK','W','sf','mode','lds','table_us')} for s in cfgs},pools=2,
                     note='4 pre-WHT(pre4)+4 GEMV+epi per layer; 2 rotating pools ~96MB; best-SK configs'))
            # raw-stream eager sequential timing on pool0 (non-graph)
            ts=[]
            for _ in range(10):
                s2=torch.cuda.Event(enable_timing=True); e2=torch.cuda.Event(enable_timing=True)
                s2.record(); l0(); e2.record(); e2.synchronize(); ts.append(s2.elapsed_time(e2)*1000)
            rm=median(ts)
            log(dict(kind='rawstream',variant=vname,median_us_per_layer=round(rm,1),ms36=round(rm*36/1000,2),tok_s=round(1000/(rm*36/1000),1)))
            del pooled,graphs,partials,ybuf; gc.collect(); torch.cuda.empty_cache()
    except Exception as ex:
        import traceback; traceback.print_exc()
        log(dict(kind='hipgraph',error=str(ex)[:300]))
    lf.close(); print('KERNEL109 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
