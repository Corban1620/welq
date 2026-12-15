"""exp105 Step2(Step1 in ticket): Col256-Par kernel benches (fused+individual) + pre-WHT opt + parity."""
import sys,os,json,time,gc,torch,shutil,statistics
sys.path[:0]=['../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from packed85 import decode_U85
from packed75 import signs
from trellis103 import build_emit, decode_tiles
from pathlib import Path
WORK=Path('../exp_opt105/work'); RES=Path('../exp_opt105/results')
def median(v):
    v=sorted(v); return v[len(v)//2]
def bench_rot(fn,copies,iters=50,warm=5):
    for _ in range(warm): fn(copies[0])
    torch.cuda.synchronize(); ts=[]
    for it in range(iters):
        s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
        s.record(); fn(copies[it%len(copies)]); e.record(); e.synchronize(); ts.append(s.elapsed_time(e)*1000)
    return median(ts)
def to_par(words_np,ntr,N):
    """canonical words [ntr*N,8] uint64 -> Par layout uint32 [ntr, N/8, 32, 4]."""
    w=words_np.reshape(ntr*N,8)
    segs=np.empty((ntr*N,32),dtype=np.uint64)
    for l in range(32):
        off=16*l; wi=off//64; o=off%64
        lo=w[:,wi]>>np.uint64(o)
        hi=np.where(o>0, w[:,wi+1]<<np.uint64(64-o) if wi+1<8 else np.uint64(0), np.uint64(0))
        segs[:,l]=(lo|hi)&np.uint64(0xFFFF)
    S=segs.reshape(ntr,N,32)
    Sg=S.reshape(ntr,N//8,8,32).transpose(0,1,3,2)  # [ntr,cg,lane,col]
    u32=(Sg[...,0::2]|(Sg[...,1::2]<<np.uint64(16))).astype(np.uint32)
    return np.ascontiguousarray(u32)
def main():
    t00=time.time()
    from torch.utils.cpp_extension import load
    shutil.rmtree(str(WORK/'extbuild105'),ignore_errors=True)
    ext=load(name='gemv105ext',sources=[str(Path('scripts/gemv105.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(WORK/'extbuild105'),verbose=False)
    print('ext105 loaded %.0fs'%(time.time()-t00),flush=True)
    lf=open(RES/'kernel105.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    nd=statistics.NormalDist()
    icdf=np.array([nd.inv_cdf(0.5+(j+0.5)/256.0) for j in range(128)],dtype=np.float32).astype(np.float16)
    lut_icdf_t=torch.from_numpy(np.ascontiguousarray(icdf).view(np.uint32).copy()).to('cuda:0')
    lut2d_np=None
    p2=WORK/'trellis_luts103.pt'
    p2exp=Path('../exp_opt103/work/trellis_luts103.pt')
    if p2exp.exists():
        lut2d_np=torch.load(str(p2exp),weights_only=False,map_location='cpu')['lut2d']
    else:
        from trellis103 import train_kmeans_nd
        torch.manual_seed(42)
        G2=torch.randn(2_000_000,2,device='cuda:0').abs()
        lut2d_np=train_kmeans_nd(G2,4096,seed=42,iters=40).half().cpu().numpy()
    lut2d_t=torch.from_numpy(np.ascontiguousarray(lut2d_np.astype(np.float16)).view(np.uint32).copy()).reshape(-1).to('cuda:0')
    emptyu=torch.empty(0,dtype=torch.uint32,device='cuda:0')
    # pre-WHT bench
    for N_ in (4096,12288):
        x=torch.randn(N_,device='cuda:0'); din=torch.ones(N_,device='cuda:0'); sv=torch.ones(N_,device='cuda:0'); o=torch.empty(N_,device='cuda:0')
        m1=bench_rot(lambda p: ext.launch_wht_pre(x,din,sv,o),[x])
        m2=bench_rot(lambda p: ext.launch_wht_pre2(x,din,sv,o),[x])
        log(dict(kind='whtpre',N=N_,old_us=round(m1,1),pre2_us=round(m2,1)))
        # parity pre2 vs pre
        o2=torch.empty(N_,device='cuda:0')
        ext.launch_wht_pre2(x,din,sv,o2); torch.cuda.synchronize()
        log(dict(kind='whtpre_parity',N=N_,maxdiff=float((o2.cpu()-o.cpu()).abs().max())))
    emit_map={}
    for VAR,vname in [(4,'V2-L14-ICDF'),(7,'V2-L14-2DLUT'),(8,'V2-L12-ICDF')]:
        if vname=='V2-L14-2DLUT':
            # L=10 variant of 2DLUT: build manually (W<16384)
            W=np.arange(1<<14,dtype=np.int64)
            h=(W*0x2C1B3C6D)&0xFFFFFFFF; h=h^(h>>16)
            idx=((h>>20)&0xFFF).astype(np.int64); sg=(h>>18)&3
            lut=lut2d_np.astype(np.float32)
            s0=np.where((sg&1),-1.0,1.0).astype(np.float32); s1=np.where((sg>>1)&1,-1.0,1.0).astype(np.float32)
            emit=np.stack([s0*lut[idx,0],s1*lut[idx,1]],axis=1).astype(np.float32)
            meta=dict(L=10,k=4,V=2,Wbits=14)
        elif vname=='V2-L12-ICDF':
            mag=icdf.astype(np.float32)
            W=np.arange(4096,dtype=np.int64)
            h=(W*0x2C1B3C6D)&0xFFFFFFFF; h=h^(h>>16)
            b0=(h>>24).astype(np.int64); b1=((h>>16)&255).astype(np.int64)
            w0=np.where((b0>>7)&1,-1.0,1.0).astype(np.float32)*mag[b0&127]
            w1=np.where((b1>>7)&1,-1.0,1.0).astype(np.float32)*mag[b1&127]
            emit=np.stack([w0,w1],axis=1).astype(np.float32); meta=dict(L=8,k=4,V=2,Wbits=12)
        else:
            emit,meta=build_emit(vname,None,None)
        emit_map[vname]=(emit,meta)
    rng=np.random.default_rng(7)
    shapes=[('q',4096,4096),('k',1024,4096),('gate',12288,4096),('down',4096,12288),
            ('QKV',6144,4096),('O',4096,4096),('GateUp',24576,4096)]
    for VAR,vname in [(4,'V2-L14-ICDF'),(7,'V2-L14-2DLUT'),(8,'V2-L12-ICDF')]:
        emit,meta=emit_map[vname]
        licdf = lut_icdf_t if VAR in (4,8) else emptyu
        l2d = lut2d_t if VAR==7 else emptyu
        for sname,M,N in shapes:
            ntr=M//256
            words_np=rng.integers(0,1<<63,size=(ntr*N,8),dtype=np.int64)
            par_np=to_par(words_np.astype(np.uint64),ntr,N)
            pk=torch.from_numpy(par_np.copy()).to('cuda:0')
            din_t=torch.tensor(signs(N),dtype=torch.float32); dout_t=torch.tensor(signs(M),dtype=torch.float32)
            torch.manual_seed(7); x=torch.randn(N); xg=x.to('cuda:0')
            onesN=torch.ones(N,device='cuda:0'); onesM=torch.ones(M,device='cuda:0')
            svec=torch.rand(N,device='cuda:0')*1.5+0.25
            xrot=torch.empty(N,device='cuda:0')
            ext.launch_wht_pre2(xg,din_t.to('cuda:0'),onesN,xrot); torch.cuda.synchronize()
            P=decode_tiles(torch.from_numpy(words_np.copy()).to('cuda:0'),emit,meta,ntr*N).reshape(ntr,N,256).permute(0,2,1).reshape(M,N)
            Wref=decode_U85(P,onesM,svec,onesN,din_t.to('cuda:0'),dout_t.to('cuda:0'),4096,128)
            y_ref=(Wref@xg).float().cpu()
            dout_c=dout_t.to('cuda:0')
            for SK in (1,4):
                yout=torch.empty(M,device='cuda:0')
                if SK==1:
                    ext.launch_colpar(pk,onesM,xrot,svec,dout_c,yout,VAR,8,1,M,N,licdf,l2d); torch.cuda.synchronize()
                else:
                    partials=torch.empty((SK,M),dtype=torch.float32,device='cuda:0')
                    ext.launch_colpar(pk,onesM,xrot,svec,dout_c,partials,VAR,8,SK,M,N,licdf,l2d); torch.cuda.synchronize()
                    ext.launch_col256_epilogue(partials,onesM,dout_c,yout,SK); torch.cuda.synchronize()
                yk=yout.cpu()
                log(dict(kind='parity',shape=sname,label=f'{vname}_SK{SK}',cos=float((yk@y_ref)/(yk.norm()*y_ref.norm())),rel_L2=float((yk-y_ref).norm()/y_ref.norm()),maxdiff=float((yk-y_ref).abs().max())))
            pbytes=int(par_np.size*4)
            nc=max(2,int(90e6//max(pbytes,1))+1)
            copies=[pk.clone() for _ in range(nc)]
            ybuf=torch.empty(M,device='cuda:0')
            for (lab,W,SK) in [('W8SK1',8,1),('W8SK4',8,4),('W8SK8',8,8),('W4SK4',4,4)]:
                if SK==1:
                    med=bench_rot(lambda p: ext.launch_colpar(p,onesM,xrot,svec,dout_c,ybuf,VAR,W,SK,M,N,licdf,l2d),copies)
                else:
                    pp=torch.empty((SK,M),dtype=torch.float32,device='cuda:0')
                    med=bench_rot(lambda p,pp=pp,SK=SK: (ext.launch_colpar(p,onesM,xrot,svec,dout_c,pp,VAR,W,SK,M,N,licdf,l2d), ext.launch_col256_epilogue(pp,onesM,dout_c,ybuf,SK)),copies)
                log(dict(kind='bench',shape=sname,label=f'{vname}_{lab}',median_us=round(med,1),eff_GBs=round(pbytes/(med*1e-6)/1e9,1)))
            # epilogue-only timing (SK4 partials)
            pp4=torch.empty((4,M),dtype=torch.float32,device='cuda:0')
            med=bench_rot(lambda p: ext.launch_col256_epilogue(pp4,onesM,dout_c,ybuf,4),[pp4])
            log(dict(kind='bench',shape=sname,label=f'{vname}_epiSK4',median_us=round(med,1)))
            Wbf=Wref.to(torch.bfloat16); xb=xg.to(torch.bfloat16)
            medbf=bench_rot(lambda w: (w@xb),[Wbf])
            log(dict(kind='bench',shape=sname,label=f'BF16_{vname}',median_us=round(medbf,1)))
            del pk,copies,P,Wref,Wbf; gc.collect(); torch.cuda.empty_cache()
            print(vname,sname,'done %.0fs'%(time.time()-t00),flush=True)
    lf.close(); print('KERNEL105 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
