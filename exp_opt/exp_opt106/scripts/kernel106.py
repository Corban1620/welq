"""exp106 Step1 kernel: Col256-Par-v2 benches (NH2D/NH4D/Raw64K) + parity + HIP-graph capture + pre-WHT."""
import sys,os,json,time,gc,torch,shutil,statistics
sys.path[:0]=['../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from packed85 import decode_U85
from packed75 import signs
from trellis103 import decode_tiles
from nh106 import build_nh2d, build_nh4d, build_raw64k, decode_nh4d
from pathlib import Path
WORK=Path('../exp_opt106/work'); RES=Path('../exp_opt106/results')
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
    w=words_np.reshape(ntr*N,8)
    segs=np.empty((ntr*N,32),dtype=np.uint64)
    for l in range(32):
        off=16*l; wi=off//64; o=off%64
        lo=w[:,wi]>>np.uint64(o)
        hi=np.where(o>0, w[:,wi+1]<<np.uint64(64-o) if wi+1<8 else np.uint64(0), np.uint64(0))
        segs[:,l]=(lo|hi)&np.uint64(0xFFFF)
    S=segs.reshape(ntr,N,32)
    Sg=S.reshape(ntr,N//8,8,32).transpose(0,1,3,2)
    u32=(Sg[...,0::2]|(Sg[...,1::2]<<np.uint64(16))).astype(np.uint32)
    return np.ascontiguousarray(u32)
def main():
    t00=time.time()
    from torch.utils.cpp_extension import load
    shutil.rmtree(str(WORK/'extbuild106'),ignore_errors=True)
    ext=load(name='gemv106ext',sources=[str(Path('scripts/gemv106.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(WORK/'extbuild106'),verbose=False)
    print('ext106 loaded %.0fs'%(time.time()-t00),flush=True)
    lf=open(RES/'kernel106.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    # LUTs
    lut2d_np=None; lut4d_np=None; lutraw_np=None
    if (WORK/'nh_luts106.pt').exists():
        d=torch.load(str(WORK/'nh_luts106.pt'),weights_only=False,map_location='cpu')
        lut2d_np=d['lut2d']
    if Path('../exp_opt103/work/trellis_lut4d103.pt').exists():
        lut4d_np=torch.load('../exp_opt103/work/trellis_lut4d103.pt',weights_only=False,map_location='cpu')['lut4d']
    emitR,lutR=build_raw64k()
    lutraw_t=torch.from_numpy(np.ascontiguousarray(lutR.astype(np.float16)).view(np.uint32).copy()).reshape(-1).to('cuda:0')
    lut2d_t=torch.from_numpy(np.ascontiguousarray(lut2d_np.astype(np.float16)).view(np.uint32).copy()).reshape(-1).contiguous().to('cuda:0') if lut2d_np is not None else None
    lut4d_u64=torch.from_numpy(np.ascontiguousarray(lut4d_np.astype(np.float16)).view(np.uint64).copy()).to('cuda:0') if lut4d_np is not None else None
    emptyu=torch.empty(0,dtype=torch.uint32,device='cuda:0')
    # pre-WHT bench
    for N_ in (4096,12288):
        x=torch.randn(N_,device='cuda:0'); din=torch.ones(N_,device='cuda:0'); sv=torch.ones(N_,device='cuda:0'); o=torch.empty(N_,device='cuda:0')
        m2=bench_rot(lambda p: ext.launch_wht_pre2(x,din,sv,o),[x])
        log(dict(kind='whtpre2',N=N_,median_us=round(m2,1)))
    emit2d,_=build_nh2d()
    emit4d,_=build_nh4d()
    emit_map={10:(emit2d,dict(L=10,k=4,V=2,Wbits=14)),11:(emit4d,dict(L=7,k=8,V=4,Wbits=15)),12:(emitR,dict(L=10,k=4,V=2,Wbits=14))}
    rng=np.random.default_rng(7)
    shapes=[('q',4096,4096),('k',1024,4096),('gate',12288,4096),('down',4096,12288),
            ('QKV',6144,4096),('O',4096,4096),('GateUp',24576,4096)]
    for VAR,vname in [(10,'NH2D'),(11,'NH4D'),(12,'Raw64K')]:
        emit,meta=emit_map[VAR]
        emit_t=torch.from_numpy(np.ascontiguousarray(emit)).to('cuda:0')
        l2d_t = lut2d_t if VAR==10 else emptyu
        l4d_t = lut4d_u64 if VAR==11 else emptyu
        lraw_t = lutraw_t if VAR==12 else emptyu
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
            if VAR==11:
                # decode NH4D via torch decode_nh4d on canonical words (bitstream identical format)
                Pflat=decode_nh4d(torch.from_numpy(words_np.copy()).to('cuda:0'),emit_t,ntr*N)
            else:
                Pflat=decode_tiles(torch.from_numpy(words_np.copy()).to('cuda:0'),emit,meta,ntr*N)
            P=Pflat.reshape(ntr,N,256).permute(0,2,1).reshape(M,N)
            Wref=decode_U85(P,onesM,svec,onesN,din_t.to('cuda:0'),dout_t.to('cuda:0'),4096,128)
            y_ref=(Wref@xg).float().cpu()
            dout_c=dout_t.to('cuda:0')
            # parity: shfl variant first (SK1), then direct-load fallback recorded
            for SF in (1,0):
                yout=torch.empty(M,device='cuda:0')
                ext.launch_colpar2(pk,onesM,xrot,svec,dout_c,yout,VAR,8,1,SF,M,N,l2d_t,l4d_t,lraw_t); torch.cuda.synchronize()
                yk=yout.cpu()
                log(dict(kind='parity',shape=sname,label=f'{vname}_SK1_shfl{SF}',cos=float((yk@y_ref)/(yk.norm()*y_ref.norm())),rel_L2=float((yk-y_ref).norm()/y_ref.norm()),maxdiff=float((yk-y_ref).abs().max())))
            pbytes=int(par_np.size*4)
            nc=max(2,int(90e6//max(pbytes,1))+1)
            copies=[pk.clone() for _ in range(nc)]
            ybuf=torch.empty(M,device='cuda:0')
            for (lab,W,SK,SF) in [('W8SK1shfl',8,1,1),('W8SK1',8,1,0),('W8SK4',8,4,0),('W8SK8',8,8,0),('W4SK1',4,1,0)]:
                if SK==1:
                    med=bench_rot(lambda p: ext.launch_colpar2(p,onesM,xrot,svec,dout_c,ybuf,VAR,W,SK,SF,M,N,l2d_t,l4d_t,lraw_t),copies)
                else:
                    pp=torch.empty((SK,M),dtype=torch.float32,device='cuda:0')
                    med=bench_rot(lambda p,pp=pp,SK=SK: (ext.launch_colpar2(p,onesM,xrot,svec,dout_c,pp,VAR,W,SK,SF,M,N,l2d_t,l4d_t,lraw_t), ext.launch_col256_epilogue(pp,onesM,dout_c,ybuf,SK)),copies)
                log(dict(kind='bench',shape=sname,label=f'{vname}_{lab}',median_us=round(med,1),eff_GBs=round(pbytes/(med*1e-6)/1e9,1)))
            if sname=='down':
                pp4=torch.empty((4,M),dtype=torch.float32,device='cuda:0')
                med=bench_rot(lambda p: ext.launch_col256_epilogue(pp4,onesM,dout_c,ybuf,4),[pp4])
                log(dict(kind='bench',shape=sname,label=f'{vname}_epiSK4',median_us=round(med,1)))
            Wbf=Wref.to(torch.bfloat16); xb=xg.to(torch.bfloat16)
            medbf=bench_rot(lambda w: (w@xb),[Wbf])
            log(dict(kind='bench',shape=sname,label=f'BF16_{vname}',median_us=round(medbf,1)))
            del pk,copies,P,Wref,Wbf; gc.collect(); torch.cuda.empty_cache()
            print(vname,sname,'done %.0fs'%(time.time()-t00),flush=True)
    # HIP graph attempt (one fused layer sequence, down shape weights rotating? static tensors)
    try:
        M,N=4096,12288
        ntr=M//256
        words_np=rng.integers(0,1<<63,size=(ntr*N,8),dtype=np.int64)
        par_np=to_par(words_np.astype(np.uint64),ntr,N)
        pk=torch.from_numpy(par_np.copy()).to('cuda:0')
        xg=torch.randn(N,device='cuda:0'); din_t=torch.tensor(signs(N),dtype=torch.float32,device='cuda:0'); dout_t=torch.tensor(signs(M),dtype=torch.float32,device='cuda:0')
        onesN=torch.ones(N,device='cuda:0'); onesM=torch.ones(M,device='cuda:0'); svec=torch.ones(N,device='cuda:0')
        xrot=torch.empty(N,device='cuda:0'); yout=torch.empty(M,device='cuda:0')
        for _ in range(3):
            ext.launch_wht_pre2(xg,din_t,onesN,xrot)
            ext.launch_colpar2(pk,onesM,xrot,svec,dout_t,yout,10,8,1,0,M,N,lut2d_t,emptyu,emptyu)
        torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            ext.launch_wht_pre2(xg,din_t,onesN,xrot)
            ext.launch_colpar2(pk,onesM,xrot,svec,dout_t,yout,10,8,1,0,M,N,lut2d_t,emptyu,emptyu)
        torch.cuda.synchronize()
        ts=[]
        for _ in range(20):
            s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
            s.record(); g.replay(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e)*1000)
        log(dict(kind='hipgraph',shape='down',median_us=round(median(ts),1),note='one layer-seq graph (pre2+colpar2 NH2D SK1)'))
    except Exception as ex:
        log(dict(kind='hipgraph',error=str(ex)[:200]))
    lf.close(); print('KERNEL106 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
