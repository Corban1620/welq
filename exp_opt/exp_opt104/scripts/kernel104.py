"""exp104 Step2: Col256 decode kernel benches (individual+fused shapes) + fused Had128 + pre-WHT opt."""
import sys,os,json,time,gc,torch,shutil,statistics
sys.path[:0]=['../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from packed85 import decode_U85
from packed75 import signs
from trellis103 import build_emit, decode_tiles
from pathlib import Path
WORK=Path('../exp_opt104/work'); RES=Path('../exp_opt104/results')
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
    shutil.rmtree(str(WORK/'extbuild104'),ignore_errors=True)
    ext=load(name='gemv104ext',sources=[str(Path('scripts/gemv104.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(WORK/'extbuild104'),verbose=False)
    print('ext104 loaded %.0fs'%(time.time()-t00),flush=True)
    lf=open(RES/'kernel104.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    nd=statistics.NormalDist()
    icdf=np.array([nd.inv_cdf(0.5+(j+0.5)/256.0) for j in range(128)],dtype=np.float32).astype(np.float16)
    lut_icdf_t=torch.from_numpy(np.ascontiguousarray(icdf).view(np.uint32).copy()).to('cuda:0')
    lut4d_np=torch.load('../exp_opt103/work/trellis_lut4d103.pt',weights_only=False,map_location='cpu')['lut4d']
    lut4d_u64=torch.from_numpy(np.ascontiguousarray(lut4d_np.astype(np.float16)).view(np.uint64).copy()).to('cuda:0')
    empty=torch.empty(0,dtype=torch.float32,device='cuda:0'); emptyu=torch.empty(0,dtype=torch.uint32,device='cuda:0')
    # pre-WHT opt bench
    for N_ in (4096,12288):
        x=torch.randn(N_,device='cuda:0'); din=torch.ones(N_,device='cuda:0'); sv=torch.ones(N_,device='cuda:0'); o=torch.empty(N_,device='cuda:0')
        m1=bench_rot(lambda p: ext.launch_wht_pre(x,din,sv,o),[x])
        m2=bench_rot(lambda p: ext.launch_wht_pre2(x,din,sv,o),[x])
        log(dict(kind='whtpre',N=N_,old_us=round(m1,1),pre2_us=round(m2,1)))
    emit_map={}
    for VAR,vname in [(4,'V2-L14-ICDF'),(5,'V4-L16-Sym4')]:
        emit_map[vname]=build_emit(vname,None,lut4d_np if vname=='V4-L16-Sym4' else None)
    rng=np.random.default_rng(7)
    shapes=[('q',4096,4096),('k',1024,4096),('gate',12288,4096),('down',4096,12288),
            ('QKV',6144,4096),('O',4096,4096),('GateUp',24576,4096)]
    for VAR,vname in [(4,'V2-L14-ICDF'),(5,'V4-L16-Sym4')]:
        emit,meta=emit_map[vname]
        licdf = lut_icdf_t if VAR in (4,) else emptyu
        l4d = lut4d_u64 if VAR==5 else emptyu
        for sname,M,N in shapes:
            ntr=M//256
            words_np=rng.integers(0,1<<63,size=(ntr*N,8),dtype=np.int64)
            pk=torch.from_numpy(words_np.copy()).to('cuda:0')
            din_t=torch.tensor(signs(N),dtype=torch.float32); dout_t=torch.tensor(signs(M),dtype=torch.float32)
            torch.manual_seed(7); x=torch.randn(N); xg=x.to('cuda:0')
            onesN=torch.ones(N,device='cuda:0'); onesM=torch.ones(M,device='cuda:0')
            svec=torch.rand(N,device='cuda:0')*1.5+0.25
            xrot=torch.empty(N,device='cuda:0')
            ext.launch_wht_pre(xg,din_t.to('cuda:0'),onesN,xrot); torch.cuda.synchronize()
            # parity (fp32x-equivalent: kernel uses fp32 xrot*svec scalar; ref via decode_U85 with sv=svec)
            Pflat=decode_tiles(torch.from_numpy(words_np.copy()).to('cuda:0'),emit,meta,ntr*N)  # [ntr*N,256]
            P=Pflat.reshape(ntr,N,256).permute(0,2,1).reshape(M,N)
            Wref=decode_U85(P,onesM,svec,onesN,din_t.to('cuda:0'),dout_t.to('cuda:0'),4096,128)
            y_ref=(Wref@xg).float().cpu()
            for SK in (1,4):
                yout=torch.empty(M,device='cuda:0')
                if SK==1:
                    ext.launch_col256(pk,onesM,xrot,svec,dout_t.to('cuda:0'),yout,VAR,1,1,M,N,licdf,emptyu,l4d); torch.cuda.synchronize()
                else:
                    partials=torch.empty((SK,M),dtype=torch.float32,device='cuda:0')
                    ext.launch_col256(pk,onesM,xrot,svec,dout_t.to('cuda:0'),partials,VAR,SK,1,M,N,licdf,emptyu,l4d); torch.cuda.synchronize()
                    ext.launch_col256_epilogue(partials,onesM,dout_t.to('cuda:0'),yout,SK); torch.cuda.synchronize()
                yk=yout.cpu()
                log(dict(kind='parity',shape=sname,label=f'{vname}_SK{SK}',cos=float((yk@y_ref)/(yk.norm()*y_ref.norm())),rel_L2=float((yk-y_ref).norm()/y_ref.norm()),maxdiff=float((yk-y_ref).abs().max())))
            pbytes=int(pk.numel()*8)
            nc=max(2,int(90e6//max(pbytes,1))+1)
            copies=[pk.clone() for _ in range(nc)]
            ybuf=torch.empty(M,device='cuda:0')
            partials4=torch.empty((4,M),dtype=torch.float32,device='cuda:0')
            partials8=torch.empty((8,M),dtype=torch.float32,device='cuda:0')
            partials2=torch.empty((2,M),dtype=torch.float32,device='cuda:0')
            for SK,pp in [(1,None),(2,partials2),(4,partials4),(8,partials8)]:
                tgt = ybuf if pp is None else pp
                med=bench_rot(lambda p,SK=SK,pp=pp: ext.launch_col256(p,onesM,xrot,svec,dout_t.to('cuda:0'),ybuf if pp is None else pp,VAR,SK,1,M,N,licdf,emptyu,l4d),copies)
                log(dict(kind='bench',shape=sname,label=f'{vname}_SK{SK}',median_us=round(med,1),eff_GBs=round(pbytes/(med*1e-6)/1e9,1)))
                if pp is not None:
                    med2=bench_rot(lambda p: ext.launch_col256_epilogue(pp,onesM,dout_t.to('cuda:0'),ybuf,SK),[pp])
                    log(dict(kind='bench',shape=sname,label=f'{vname}_epiSK{SK}',median_us=round(med2,1)))
            # BF16 fused/indiv matvec
            Wbf=Wref.to(torch.bfloat16); xb=xg.to(torch.bfloat16)
            medbf=bench_rot(lambda w: (w@xb),[Wbf])
            log(dict(kind='bench',shape=sname,label=f'BF16_{vname}',median_us=round(medbf,1)))
            del pk,copies,P,Wref,Wbf,partials2,partials4,partials8; gc.collect(); torch.cuda.empty_cache()
            print(vname,sname,'done %.0fs'%(time.time()-t00),flush=True)
    lf.close(); print('KERNEL104 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
