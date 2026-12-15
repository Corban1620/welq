"""exp110 Step2: Col256-Par-v5 correctness+KPI sweep on V2-L14-ICDF, V2-L14/L15/L16-2DLUT-KM, V4-L16-KMeans4D."""
import sys,os,json,time,statistics,gc,torch,shutil
sys.path[:0]=['../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from torch.utils.cpp_extension import load
from packed85 import decode_U85
from packed75 import signs
from trellis103 import decode_tiles
from kernel106 import to_par
from codebooks110 import build_luts, make_emit
from pathlib import Path
WORK=Path('../exp_opt110/work'); RES=Path('../exp_opt110/results'); DEV='cuda:0'
def main():
    t00=time.time()
    lf=open(RES/'kernel110.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    ext=load(name='gemv110ext',sources=[str(Path('scripts/gemv110.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(WORK/'extbuild110'),verbose=False)
    print('ext110 loaded %.0fs'%(time.time()-t00),flush=True)
    luts=build_luts()
    lut2d_t=torch.from_numpy(np.ascontiguousarray(luts['lut2d_km'].astype(np.float16)).view(np.uint32).reshape(-1).copy()).to(DEV)
    u32=np.ascontiguousarray(luts['lut4d_km'].astype(np.float16)).view(np.uint32).reshape(2048,2)
    u64=(u32[:,0].astype(np.uint64)|(u32[:,1].astype(np.uint64)<<32))
    lut4d_t=torch.from_numpy(u64.copy()).to(DEV)
    icdf_u16=luts['icdf_mag'].astype(np.float16).view(np.uint16)
    icdf_pack=(icdf_u16[0::2].astype(np.uint32)|(icdf_u16[1::2].astype(np.uint32)<<np.uint32(16))).reshape(64)
    icdf_t=torch.from_numpy(np.ascontiguousarray(icdf_pack).copy()).to(DEV)
    emptyu=torch.empty(0,dtype=torch.uint32,device=DEV)
    empty64=torch.empty(0,dtype=torch.uint64,device=DEV)
    VARIANTS=[(23,'V2-L14-ICDF',icdf_t,empty64),
              (20,'V2-L14-2DLUT-KM',lut2d_t,empty64),
              (21,'V2-L15-2DLUT-KM',lut2d_t,empty64),
              (22,'V2-L16-2DLUT-KM',lut2d_t,empty64),
              (24,'V4-L16-KMeans4D',emptyu,lut4d_t)]
    shapes=[('QKV',6144,4096),('O',4096,4096),('GateUp',24576,4096),('Down',4096,12288)]
    rng=np.random.default_rng(7)
    bestcfg={}
    par_ok={}
    for VAR,vname,l2d_t,l4d_t in VARIANTS:
        emit_np,meta,lut=make_emit(vname)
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
            # parity: SF {0,2} x LDS {0,1}, MODE0
            for SF in (0,2):
                for LDS in (0,1):
                    yout=torch.empty(M,device=DEV)
                    ext.launch_colpar5(pk,onesM,xrot,svec,dout_c,yout,VAR,8,1,SF,0,LDS,M,N,l2d_t,l4d_t); torch.cuda.synchronize()
                    yk=yout.cpu()
                    cos=float((yk@y_ref)/(yk.norm()*y_ref.norm())); rel=float((yk-y_ref).norm()/y_ref.norm()); mxd=float((yk-y_ref).abs().max())
                    ok=bool(cos>=0.999999 and rel<=1e-5)
                    par_ok[(vname,sname,SF)]=bool(ok and cos>=0.999999 and rel<=2e-4)
                    log(dict(kind='parity',variant=vname,shape=sname,sf=SF,lds=LDS,cos=cos,rel_L2=rel,maxdiff=mxd,pass_strict=ok,pass_gate=bool(cos>=0.999999 and rel<=2e-4)))
            pbytes=int(par_np.size*4)
            nc=max(2,int(90e6//max(pbytes,1))+1)
            copies=[pk.clone() for _ in range(nc)]
            del P,Wref; gc.collect(); torch.cuda.empty_cache()
            ybuf=torch.empty(M,device=DEV)
            partials=torch.empty((32,M),dtype=torch.float32,device=DEV)
            def bench(fn):
                for _ in range(3): fn(copies[0])
                torch.cuda.synchronize()
                s1=torch.cuda.Event(enable_timing=True); e1=torch.cuda.Event(enable_timing=True)
                s1.record()
                for it in range(25): fn(copies[it%len(copies)])
                e1.record(); e1.synchronize(); return s1.elapsed_time(e1)*1000.0/25
            for SF in (0,2):
                if not par_ok[(vname,sname,SF)]: continue
                for LDS in (0,1):
                    for W in (2,4,8):
                        for SK in (1,2,4,8,16,32):
                            if W==2 and SK>8: continue
                            if SK==1:
                                def fn_core(cp,SF=SF,LDS=LDS,W=W):
                                    ext.launch_colpar5(cp,onesM,xrot,svec,dout_c,ybuf,VAR,W,1,SF,0,LDS,M,N,l2d_t,l4d_t)
                                us=bench(fn_core); core_us=us; epi_us=0.0
                            else:
                                pp=partials[:SK]
                                def fn_full(cp,SF=SF,LDS=LDS,W=W,SK=SK,pp=pp):
                                    ext.launch_colpar5(cp,onesM,xrot,svec,dout_c,pp,VAR,W,SK,SF,0,LDS,M,N,l2d_t,l4d_t)
                                    ext.launch_col256_epilogue2(pp,onesM,dout_c,ybuf,SK)
                                def fn_core(cp,SF=SF,LDS=LDS,W=W,SK=SK,pp=pp):
                                    ext.launch_colpar5(cp,onesM,xrot,svec,dout_c,pp,VAR,W,SK,SF,0,LDS,M,N,l2d_t,l4d_t)
                                us=bench(fn_full); core_us=bench(fn_core)
                                def ef():
                                    ext.launch_col256_epilogue2(pp,onesM,dout_c,ybuf,SK)
                                for _ in range(10): ef()
                                torch.cuda.synchronize(); s1=torch.cuda.Event(enable_timing=True); e1=torch.cuda.Event(enable_timing=True)
                                s1.record()
                                for _ in range(100): ef()
                                e1.record(); e1.synchronize(); epi_us=s1.elapsed_time(e1)*1000.0/100
                            rec=dict(kind='bench',variant=vname,shape=sname,sf=SF,lds=LDS,W=W,SK=SK,table_us=round(us,2),core_us=round(core_us,2),epi_us=round(epi_us,2),eff_GBs=round(pbytes/(us*1e-6)/1e9,1))
                            log(rec)
                            key=(vname,sname)
                            if key not in bestcfg or us<bestcfg[key]['table_us']:
                                bestcfg[key]=dict(table_us=us,core_us=core_us,epi_us=epi_us,mode=0,sf=SF,lds=LDS,W=W,SK=SK,eff_GBs=rec['eff_GBs'])
            if VAR==23:
                Wbf=torch.zeros(M,N,dtype=torch.bfloat16,device=DEV); xb=xg.to(torch.bfloat16)
                for _ in range(3): Wbf@xb
                torch.cuda.synchronize(); s1=torch.cuda.Event(enable_timing=True); e1=torch.cuda.Event(enable_timing=True)
                s1.record()
                for _ in range(20): Wbf@xb
                e1.record(); e1.synchronize()
                log(dict(kind='bench',variant='BF16',shape=sname,table_us=round(s1.elapsed_time(e1)*1000.0/20,2)))
            del pk,copies,partials,ybuf,words_np,par_np; gc.collect(); torch.cuda.empty_cache()
            # log bestcfg for this shape
            r=bestcfg[(vname,sname)]
            log(dict(kind='bestcfg',variant=vname,shape=sname,**r))
            print(vname,sname,'best %.2f'%r['table_us'],'SK',r['SK'],'W',r['W'],'%.0fs'%(time.time()-t00),flush=True)
    # totals from pre4 timing (reuse exp109 pre4 known? measure here quickly)
    x=torch.randn(4096,device=DEV); din=torch.tensor(signs(4096),dtype=torch.float32,device=DEV); sv=torch.ones(4096,device=DEV); o=torch.empty(4096,device=DEV)
    for _ in range(10): ext.launch_wht_pre4(x,din,sv,o)
    torch.cuda.synchronize(); s1=torch.cuda.Event(enable_timing=True); e1=torch.cuda.Event(enable_timing=True)
    s1.record()
    for _ in range(100): ext.launch_wht_pre4(x,din,sv,o)
    e1.record(); e1.synchronize(); pre4_us=s1.elapsed_time(e1)*1000.0/100
    log(dict(kind='whtpre',N=4096,pre4_us=round(pre4_us,2)))
    pre_ms=(108+36)*pre4_us/1000
    for VAR,vname,l2d_t,l4d_t in VARIANTS:
        if all((vname,s) in bestcfg for s in ['QKV','O','GateUp','Down']):
            gemv_ms=sum(bestcfg[(vname,s)]['table_us'] for s in ['QKV','O','GateUp','Down'])*36/1000
            log(dict(kind='total',variant=vname,gemv_ms=round(gemv_ms,2),pre_ms=round(pre_ms,2),total_ms=round(gemv_ms+pre_ms,2),tok_s=round(1000/(gemv_ms+pre_ms),1)))
    lf.close(); print('KERNEL110 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
