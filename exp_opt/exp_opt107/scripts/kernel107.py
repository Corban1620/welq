"""exp107 Step1 kernel: Col256-Par-v3 (2DLUTH/NH2D/Raw64K) benches + parity + HIP graph + pre-WHT2."""
import sys,os,json,time,gc,torch,shutil,statistics
sys.path[:0]=['../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from packed85 import decode_U85
from packed75 import signs
from trellis103 import decode_tiles
from quant107 import get_emit106
from kernel106 import to_par
from pathlib import Path
WORK=Path('../exp_opt107/work'); RES=Path('../exp_opt107/results')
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
    shutil.rmtree(str(WORK/'extbuild107'),ignore_errors=True)
    ext=load(name='gemv107ext',sources=[str(Path('scripts/gemv107.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(WORK/'extbuild107'),verbose=False)
    print('ext107 loaded %.0fs'%(time.time()-t00),flush=True)
    lf=open(RES/'kernel107.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    # LUTs
    lut2d_np=torch.load('../exp_opt106/work/nh_luts106.pt',weights_only=False,map_location='cpu')['lut2d']
    lut2d_t=torch.from_numpy(np.ascontiguousarray(lut2d_np.astype(np.float16)).view(np.uint32).copy()).reshape(-1).contiguous().to('cuda:0')
    from nh106 import build_raw64k
    _e,lutR=build_raw64k()
    lutraw_t=torch.from_numpy(np.ascontiguousarray(lutR.astype(np.float16)).view(np.uint32).copy()).reshape(-1).contiguous().to('cuda:0')
    emptyu=torch.empty(0,dtype=torch.uint32,device='cuda:0')
    empty64=torch.empty(0,dtype=torch.uint64,device='cuda:0')
    for N_ in (4096,12288):
        x=torch.randn(N_,device='cuda:0'); din=torch.ones(N_,device='cuda:0'); sv=torch.ones(N_,device='cuda:0'); o=torch.empty(N_,device='cuda:0')
        m2=bench_rot(lambda p: ext.launch_wht_pre2(x,din,sv,o),[x])
        log(dict(kind='whtpre2',N=N_,median_us=round(m2,1)))
    # emit tables for parity decode
    emit10,meta10,_=get_emit106('V2-L14-NH2D')
    emit14,meta14,_=get_emit106('V2-L10-2DLUTH')
    emit12,meta12,_=get_emit106('V2-L14-Raw64K')
    rng=np.random.default_rng(7)
    shapes=[('q',4096,4096),('k',1024,4096),('gate',12288,4096),('down',4096,12288),
            ('QKV',6144,4096),('O',4096,4096),('GateUp',24576,4096)]
    for VAR,vname,emit,meta in [(14,'2DLUTH',emit14,meta14),(10,'NH2D',emit10,meta10),(12,'Raw64K',emit12,meta12)]:
        emit_np=emit.cpu().numpy()
        l2d_t = lut2d_t if VAR in (10,14) else emptyu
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
            P=decode_tiles(torch.from_numpy(words_np.copy()).to('cuda:0'),emit_np,meta,ntr*N).reshape(ntr,N,256).permute(0,2,1).reshape(M,N)
            Wref=decode_U85(P,onesM,svec,onesN,din_t.to('cuda:0'),dout_t.to('cuda:0'),4096,128)
            y_ref=(Wref@xg).float().cpu()
            dout_c=dout_t.to('cuda:0')
            for SF in (0,):
                yout=torch.empty(M,device='cuda:0')
                ext.launch_colpar2(pk,onesM,xrot,svec,dout_c,yout,VAR,8,1,SF,M,N,l2d_t,emptyu,lraw_t); torch.cuda.synchronize()
                yk=yout.cpu()
                log(dict(kind='parity',shape=sname,label=f'{vname}_SK1_sf{SF}',cos=float((yk@y_ref)/(yk.norm()*y_ref.norm())),rel_L2=float((yk-y_ref).norm()/y_ref.norm()),maxdiff=float((yk-y_ref).abs().max())))
            pbytes=int(par_np.size*4)
            nc=max(2,int(90e6//max(pbytes,1))+1)
            copies=[pk.clone() for _ in range(nc)]
            ybuf=torch.empty(M,device='cuda:0')
            for (lab,W,SK,SF) in [('W8SK1',8,1,0),('W8SK4',8,4,0),('W8SK8',8,8,0),('W4SK1',4,1,0)]:
                if SK==1:
                    med=bench_rot(lambda p: ext.launch_colpar2(p,onesM,xrot,svec,dout_c,ybuf,VAR,W,SK,SF,M,N,l2d_t,emptyu,lraw_t),copies)
                else:
                    pp=torch.empty((SK,M),dtype=torch.float32,device='cuda:0')
                    med=bench_rot(lambda p,pp=pp,SK=SK: (ext.launch_colpar2(p,onesM,xrot,svec,dout_c,pp,VAR,W,SK,SF,M,N,l2d_t,emptyu,lraw_t), ext.launch_col256_epilogue(pp,onesM,dout_c,ybuf,SK)),copies)
                log(dict(kind='bench',shape=sname,label=f'{vname}_{lab}',median_us=round(med,1),eff_GBs=round(pbytes/(med*1e-6)/1e9,1)))
            Wbf=Wref.to(torch.bfloat16); xb=xg.to(torch.bfloat16)
            medbf=bench_rot(lambda w: (w@xb),[Wbf])
            log(dict(kind='bench',shape=sname,label=f'BF16_{vname}',median_us=round(medbf,1)))
            del pk,copies,P,Wref,Wbf; gc.collect(); torch.cuda.empty_cache()
            print(vname,sname,'done %.0fs'%(time.time()-t00),flush=True)
    # HIP graph: one fused layer (QKV->O->GateUp->Down with preWHT between), static tensors
    try:
        din_t=torch.tensor(signs(4096),dtype=torch.float32,device='cuda:0'); doutM={}
        onesN=torch.ones(4096,device='cuda:0'); onesN12=torch.ones(12288,device='cuda:0')
        xg=torch.randn(4096,device='cuda:0'); xg12=torch.randn(12288,device='cuda:0')
        svec=torch.ones(4096,device='cuda:0'); svec12=torch.ones(12288,device='cuda:0')
        xrot=torch.empty(4096,device='cuda:0'); xrot12=torch.empty(12288,device='cuda:0')
        packs={}
        for nm,M,N in [('QKV',6144,4096),('O',4096,4096),('GateUp',24576,4096),('Down',4096,12288)]:
            ntr=M//256
            words_np=rng.integers(0,1<<63,size=(ntr*N,8),dtype=np.int64)
            par_np=to_par(words_np.astype(np.uint64),ntr,N)
            packs[nm]=(torch.from_numpy(par_np.copy()).to('cuda:0'),M,N)
            doutM[nm]=torch.tensor(signs(M),dtype=torch.float32,device='cuda:0')
        ybuf={nm:torch.empty(packs[nm][1],device='cuda:0') for nm in packs}
        onesQ=torch.ones(6144,device='cuda:0'); onesO=torch.ones(4096,device='cuda:0'); onesGU=torch.ones(24576,device='cuda:0'); onesD=torch.ones(4096,device='cuda:0')
        din12=torch.tensor(signs(12288),dtype=torch.float32,device='cuda:0')
        def layer():
            ext.launch_wht_pre2(xg,din_t,onesN,xrot)
            ext.launch_colpar2(packs['QKV'][0],onesQ,xrot,svec,doutM['QKV'],ybuf['QKV'],14,8,1,0,6144,4096,lut2d_t,emptyu,lutraw_t)
            ext.launch_colpar2(packs['O'][0],onesO,xrot,svec,doutM['O'],ybuf['O'],14,8,1,0,4096,4096,lut2d_t,emptyu,lutraw_t)
            ext.launch_colpar2(packs['GateUp'][0],onesGU,xrot,svec,doutM['GateUp'],ybuf['GateUp'],14,8,1,0,24576,4096,lut2d_t,emptyu,lutraw_t)
            ext.launch_wht_pre2(xg12,din12,onesN12,xrot12)
            ext.launch_colpar2(packs['Down'][0],onesD,xrot12,svec12,doutM['Down'],ybuf['Down'],14,8,1,0,4096,12288,lut2d_t,emptyu,lutraw_t)
        for _ in range(3): layer()
        torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            layer()
        ts=[]
        for _ in range(20):
            s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
            s.record(); g.replay(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e)*1000)
        med=median(ts)
        log(dict(kind='hipgraph',median_us_per_layer=round(med,1),ms36=round(med*36/1000,2),note='one fused layer graph (pre2+QKV+O+GateUp+pre2+Down), 2DLUTH SK1 directed-load'))
        # raw stream sum for comparison (SK1 launches back-to-back)
        ts2=[]
        for _ in range(20):
            s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
            s.record(); layer(); e.record(); e.synchronize(); ts2.append(s.elapsed_time(e)*1000)
        log(dict(kind='rawstream',median_us_per_layer=round(median(ts2),1),ms36=round(median(ts2)*36/1000,2)))
    except Exception as ex:
        log(dict(kind='hipgraph',error=str(ex)[:300]))
    lf.close(); print('KERNEL107 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
