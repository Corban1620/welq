"""exp103 Step2: trellis decode kernel benches (individual + fused shapes, synthetic streams) + WHT closure timing."""
import sys,os,json,time,gc,torch,shutil
sys.path[:0]=['../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from packed85 import decode_U85
from packed75 import signs
from trellis103 import build_emit, decode_tiles
from pathlib import Path
WORK=Path('../exp_opt103/work'); RES=Path('../exp_opt103/results')
def median(v):
    v=sorted(v); return v[len(v)//2]
def bench_rot(fn,copies,iters=50,warm=5):
    for _ in range(warm): fn(copies[0])
    torch.cuda.synchronize(); ts=[]
    for it in range(iters):
        s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
        s.record(); fn(copies[it%len(copies)]); e.record(); e.synchronize(); ts.append(s.elapsed_time(e)*1000)
    return median(ts)
def main():
    t00=time.time()
    from torch.utils.cpp_extension import load
    shutil.rmtree(str(WORK/'extbuild103'),ignore_errors=True)
    ext=load(name='gemv103ext',sources=[str(Path('scripts/gemv103.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(WORK/'extbuild103'),verbose=False)
    print('ext103 loaded %.0fs'%(time.time()-t00),flush=True)
    lf=open(RES/'kernel103.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    # LUTs
    d=np.load if False else None
    import torch as _t
    luts=torch.load(str(WORK/'trellis_luts103.pt'),weights_only=False,map_location='cpu') if (WORK/'trellis_luts103.pt').exists() else None
    lut4d_t=None
    if (WORK/'trellis_lut4d103.pt').exists():
        lut4d_t=torch.load(str(WORK/'trellis_lut4d103.pt'),weights_only=False,map_location='cpu')['lut4d']
    if luts is None:
        # retrain 2d + load 4d from separate file if present
        from trellis103 import train_kmeans_nd
        torch.manual_seed(42)
        G2=torch.randn(2_000_000,2,device='cuda:0').abs()
        lut2d=train_kmeans_nd(G2,4096,seed=42,iters=40).half().cpu().numpy()
        icdf=None
        import statistics
        nd=statistics.NormalDist()
        icdf=np.array([nd.inv_cdf(0.5+(j+0.5)/256.0) for j in range(128)],dtype=np.float32)
        luts=dict(lut2d=lut2d,icdf_mag=icdf)
    icdf_mag=luts['icdf_mag'].astype(np.float16)
    lut_icdf_t=torch.from_numpy(np.ascontiguousarray(icdf_mag).view(np.uint32).copy()).to('cuda:0')  # [64]
    lut2d_t=torch.from_numpy(np.ascontiguousarray(luts['lut2d'].astype(np.float16)).view(np.uint32).copy()).to('cuda:0')  # [4096,2]->[4096] uint32? view gives [4096,1]
    lut2d_t=lut2d_t.reshape(-1)
    if lut4d_t is None:
        from trellis103 import train_kmeans_nd
        torch.manual_seed(42)
        G4=torch.randn(2_000_000,4,device='cuda:0').abs()
        lut4d_t=train_kmeans_nd(G4,2048,seed=42,iters=40).half().cpu().numpy()
    lut4d_u64=torch.from_numpy(np.ascontiguousarray(lut4d_t.astype(np.float16)).view(np.uint64).copy()).to('cuda:0')
    empty=torch.empty(0,dtype=torch.float32,device='cuda:0'); empty32=torch.empty(0,dtype=torch.int32,device='cuda:0')
    emptyu=torch.empty(0,dtype=torch.uint32,device='cuda:0')
    def LUTs():
        return lut_icdf_t,lut2d_t,lut4d_u64
    # WHT timing
    for N_ in (4096,12288):
        x=torch.randn(N_,device='cuda:0'); din=torch.ones(N_,device='cuda:0'); sv=torch.ones(N_,device='cuda:0'); o=torch.empty(N_,device='cuda:0')
        med=bench_rot(lambda p: ext.launch_wht_pre(x,din,sv,o),[x])
        log(dict(kind='wht',what='pre',N=N_,median_us=round(med,1)))
    for M_ in (1024,4096,6144,12288,24576):
        y=torch.randn(M_,device='cuda:0'); dout=torch.ones(M_,device='cuda:0'); o=torch.empty(M_,device='cuda:0')
        med=bench_rot(lambda p: ext.launch_wht_post(y,dout,o),[y])
        log(dict(kind='wht',what='post',M=M_,median_us=round(med,1)))
    for N_ in (4096,12288):
        x=torch.randn(N_,device='cuda:0'); sv=torch.randn(N_,device='cuda:0')
        med=bench_rot(lambda p: (x*sv).to(torch.float16),[x])
        log(dict(kind='wht',what='svscale_half',N=N_,median_us=round(med,1)))
    rng=np.random.default_rng(7)
    variants=[(1,'V1-L16'),(2,'V2-L16-ICDF'),(4,'V2-L14-ICDF'),(5,'V4-L16-Sym4')]
    shapes=[('q',4096,4096),('k',1024,4096),('gate',12288,4096),('down',4096,12288),
            ('QKV',6144,4096),('O',4096,4096),('GateUp',24576,4096)]
    l_icdf,l_2d,l_4d=LUTs()
    for VAR,vname in variants:
        emit,meta=build_emit(vname,luts['lut2d'] if vname=='V2-L16-2DLUT' else None,lut4d_t if vname=='V4-L16-Sym4' else None)
        licdf = l_icdf if VAR in (1,2,4) else emptyu
        l2d = l_2d if VAR==3 else emptyu
        l4d = lut4d_u64 if VAR==5 else emptyu
        for sname,M,N in shapes:
            tiles=M*(N//256)
            words_np=rng.integers(0,1<<63,size=(tiles,8),dtype=np.int64)
            pk=torch.from_numpy(words_np.copy()).to('cuda:0')  # viewed as uint4 stream [tiles,4]uint4 via cast in kernel (int64 pairs)
            din_t=torch.tensor(signs(N),dtype=torch.float32); dout_t=torch.tensor(signs(M),dtype=torch.float32)
            torch.manual_seed(7); x=torch.randn(N); xg=x.to('cuda:0')
            onesN=torch.ones(N,device='cuda:0'); onesM=torch.ones(M,device='cuda:0')
            xrot=torch.empty(N,device='cuda:0'); yrot=torch.empty(M,device='cuda:0'); yout=torch.empty(M,device='cuda:0')
            ext.launch_wht_pre(xg,din_t.to('cuda:0'),onesN,xrot); torch.cuda.synchronize()
            xh2=xrot.to(torch.float16).view(torch.int32).contiguous()
            # parity fp32x (su=1, beta=1 synthetic)
            P=decode_tiles(torch.from_numpy(words_np.copy()).to('cuda:0'),emit,meta,tiles).reshape(M,N)
            Wref=decode_U85(P,onesM,onesN,onesN,din_t.to('cuda:0'),dout_t.to('cuda:0'),4096,128)
            y_ref=(Wref@xg).float().cpu()
            for lab,xh_,xf_,xm in [('fp32x',empty32,xrot.contiguous(),0),('fp16x',xh2,empty,1)]:
                yrot.zero_()
                ext.launch_trellis(pk,onesM,xh_,xf_,yrot,1,32,1,xm,VAR,licdf,l2d,l4d); torch.cuda.synchronize()
                ext.launch_wht_post(yrot,dout_t.to('cuda:0'),yout); torch.cuda.synchronize()
                yk=yout.cpu()
                log(dict(kind='parity',shape=sname,label=f'{vname}_{lab}',cos=float((yk@y_ref)/(yk.norm()*y_ref.norm())),rel_L2=float((yk-y_ref).norm()/y_ref.norm()),maxdiff=float((yk-y_ref).abs().max())))
            pbytes=int(pk.numel()*8)
            nc=max(2,int(90e6//max(pbytes,1))+1)
            copies=[pk.clone() for _ in range(nc)]
            for lab,tpr,lds,xm in [('T32U8LDS',32,1,1),('T32U8g',32,0,1),('T16U8LDS',16,1,1),('T8U8LDS',8,1,1)]:
                med=bench_rot(lambda p,tpr=tpr,lds=lds: ext.launch_trellis(p,onesM,xh2,empty,yrot,1,tpr,lds,1,VAR,licdf,l2d,l4d),copies)
                log(dict(kind='bench',shape=sname,label=f'{vname}_{lab}',median_us=round(med,1),eff_GBs=round(pbytes/(med*1e-6)/1e9,1)))
            med=bench_rot(lambda p: ext.launch_trellis(p,onesM,xh2,empty,yrot,0,32,1,1,VAR,licdf,l2d,l4d),copies)
            log(dict(kind='bench',shape=sname,label=f'{vname}_load',median_us=round(med,1),eff_GBs=round(pbytes/(med*1e-6)/1e9,1)))
            med=bench_rot(lambda p: ext.launch_trellis(p,onesM,empty32,xrot.contiguous(),yrot,1,32,1,0,VAR,licdf,l2d,l4d),copies)
            log(dict(kind='bench',shape=sname,label=f'{vname}_T32fp32x',median_us=round(med,1),eff_GBs=round(pbytes/(med*1e-6)/1e9,1)))
            del pk,copies,P,Wref; gc.collect(); torch.cuda.empty_cache()
            print(vname,sname,'done %.0fs'%(time.time()-t00),flush=True)
    lf.close(); print('KERNEL103 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
