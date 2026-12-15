"""exp110 Step2b: fresh-process heated-clock best-SK HIP-Graph roofline for all Step-2 codebooks."""
import sys,os,json,time,torch,statistics
sys.path[:0]=['../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from torch.utils.cpp_extension import load
from packed75 import signs
from kernel106 import to_par
from codebooks110 import build_luts, make_emit
WORK=Path('../exp_opt110/work'); RES=Path('../exp_opt110/results'); DEV='cuda:0'
def main():
    t00=time.time()
    lf=open(RES/'graph110.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    ext=load(name='gemv110ext',sources=[str(Path('scripts/gemv110.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(WORK/'extbuild110'),verbose=False)
    luts=build_luts()
    lut2d_t=torch.from_numpy(np.ascontiguousarray(luts['lut2d_km'].astype(np.float16)).view(np.uint32).reshape(-1).copy()).to(DEV)
    u32=np.ascontiguousarray(luts['lut4d_km'].astype(np.float16)).view(np.uint32).reshape(2048,2)
    u64=(u32[:,0].astype(np.uint64)|(u32[:,1].astype(np.uint64)<<32))
    lut4d_t=torch.from_numpy(u64.copy()).to(DEV)
    i16=luts['icdf_mag'].astype(np.float16).view(np.uint16)
    ipack=(i16[0::2].astype(np.uint32)|(i16[1::2].astype(np.uint32)<<np.uint32(16))).reshape(64)
    icdf_t=torch.from_numpy(np.ascontiguousarray(ipack).copy()).to(DEV)
    emptyu=torch.empty(0,dtype=torch.uint32,device=DEV)
    empty64=torch.empty(0,dtype=torch.uint64,device=DEV)
    best={}
    for l in open(RES/'kernel110.jsonl'):
        r=json.loads(l)
        if r.get('kind')=='bestcfg': best[(r['variant'],r['shape'])]=r
    shapes=[('QKV',6144,4096),('O',4096,4096),('GateUp',24576,4096),('Down',4096,12288)]
    specs=[(23,'V2-L14-ICDF',icdf_t,empty64),(20,'V2-L14-2DLUT-KM',lut2d_t,empty64),(21,'V2-L15-2DLUT-KM',lut2d_t,empty64),(22,'V2-L16-2DLUT-KM',lut2d_t,empty64),(24,'V4-L16-KMeans4D',emptyu,lut4d_t)]
    rng=np.random.default_rng(11)
    for VAR,vname,l2d_t,l4d_t in specs:
        if not all((vname,s) in best for s,_,_ in shapes): continue
        cfgs={s:dict(SK=best[(vname,s)]['SK'],W=best[(vname,s)]['W'],sf=best[(vname,s)]['sf'],mode=0,lds=best[(vname,s)]['lds'],table_us=best[(vname,s)]['table_us']) for s,_,_ in shapes}
        pools=[]
        for pool in range(2):
            pk={}; par={}
            for nm,M,N in shapes:
                ntr=M//256
                wnp=rng.integers(0,1<<63,size=(ntr*N,8),dtype=np.int64)
                par_np=to_par(wnp.astype(np.uint64),ntr,N)
                pk[nm]=torch.from_numpy(par_np.copy()).to(DEV)
                par[nm]=dict(M=M,N=N)
            pools.append((pk,par))
        ones={nm:torch.ones(M,device=DEV) for nm,M,N in shapes}
        doutM={nm:torch.tensor(signs(M),dtype=torch.float32,device=DEV) for nm,M,N in shapes}
        svec4096=torch.ones(4096,device=DEV); svec12288=torch.ones(12288,device=DEV)
        onesN4096=torch.ones(4096,device=DEV); onesN12288=torch.ones(12288,device=DEV)
        din4096=torch.tensor(signs(4096),dtype=torch.float32,device=DEV); din12288=torch.tensor(signs(12288),dtype=torch.float32,device=DEV)
        xa=torch.randn(4096,device=DEV); xb2=torch.randn(4096,device=DEV); xc=torch.randn(4096,device=DEV); xd=torch.randn(12288,device=DEV)
        xrot=torch.empty(4096,device=DEV); xrot12=torch.empty(12288,device=DEV)
        ybuf={s:torch.empty(M,device=DEV) for s,M,N in shapes}
        partials={s:torch.empty((cfgs[s]['SK'],M),dtype=torch.float32,device=DEV) for s,M,N in shapes}
        def run_proj(pk,par,nm,inp_t,xr,svec,su_t,N):
            M=par[nm]['M']; c=cfgs[nm]
            ext.launch_wht_pre4(inp_t, din4096 if N==4096 else din12288, onesN4096 if N==4096 else onesN12288, xr)
            if c['SK']==1:
                ext.launch_colpar5(pk[nm],su_t,xr,svec,doutM[nm],ybuf[nm],VAR,c['W'],1,c['sf'],0,c['lds'],M,N,l2d_t,l4d_t)
            else:
                ext.launch_colpar5(pk[nm],su_t,xr,svec,doutM[nm],partials[nm],VAR,c['W'],c['SK'],c['sf'],0,c['lds'],M,N,l2d_t,l4d_t)
                ext.launch_col256_epilogue2(partials[nm],su_t,doutM[nm],ybuf[nm],c['SK'])
        def make_layer(pool):
            pk,par=pool
            def layer():
                run_proj(pk,par,'QKV',xa,xrot,svec4096,ones['QKV'],4096)
                run_proj(pk,par,'O',xb2,xrot,svec4096,ones['O'],4096)
                run_proj(pk,par,'GateUp',xc,xrot,svec4096,ones['GateUp'],4096)
                run_proj(pk,par,'Down',xd,xrot12,svec12288,ones['Down'],12288)
            return layer
        l0=make_layer(pools[0]); l1=make_layer(pools[1])
        for _ in range(4): l0(); l1()
        torch.cuda.synchronize()
        l0(); torch.cuda.synchronize()
        yref={s:ybuf[s].clone() for s in ybuf}
        g0=torch.cuda.CUDAGraph(); g1=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g0): l0()
        with torch.cuda.graph(g1): l1()
        ybuf['Down'].zero_(); g0.replay(); torch.cuda.synchronize()
        gdiff=float((ybuf['Down']-yref['Down']).abs().max())
        def timed(fn,n=30):
            torch.cuda.synchronize(); s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(n): fn()
            e.record(); e.synchronize(); return s.elapsed_time(e)*1000.0/n
        burn_a=torch.randn(2048,2048,device=DEV); burn_b=torch.randn(2048,2048,device=DEV); burn_c=torch.empty(2048,2048,device=DEV)
        def heat():
            for _ in range(30): torch.mm(burn_a,burn_b,out=burn_c)
            torch.cuda.synchronize()
        ii=[0]
        def grot():
            ii[0]+=1
            (g0 if ii[0]%2 else g1).replay()
        heat()
        gr=[timed(grot,n=30) for _ in range(3)]
        g_us=statistics.median(gr)
        jj=[0]
        def erot():
            jj[0]+=1
            (l0 if jj[0]%2 else l1)()
        heat()
        e_us=statistics.median([timed(erot,n=20) for _ in range(3)])
        heat()
        h_us=timed(lambda: g0.replay(),n=30)
        del burn_a,burn_b,burn_c
        log(dict(kind='hipgraph',variant=vname,us_per_layer=round(g_us,1),us_per_layer_min=round(min(gr),1),runs=[round(x,1) for x in gr],ms36=round(g_us*36/1000,2),tok_s=round(1000/(g_us*36/1000),1),
                 graph_rel_maxdiff=gdiff,cfgs=cfgs,pools=2,note='4 pre-WHT(pre4)+4 GEMV+epi per layer; 2 rotating pools ~96MB cold; best-SK'))
        log(dict(kind='graph_hot',variant=vname,us_per_layer=round(h_us,1),ms36=round(h_us*36/1000,2)))
        log(dict(kind='eager_rotate',variant=vname,us_per_layer=round(e_us,1),ms36=round(e_us*36/1000,2),tok_s=round(1000/(e_us*36/1000),1)))
        del g0,g1,pools; torch.cuda.empty_cache()
    lf.close(); print('GRAPH110 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
