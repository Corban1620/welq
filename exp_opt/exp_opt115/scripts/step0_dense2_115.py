"""exp115 Step0.1: restore 2.0-bpw dense Col256-Par fast path (k=4, 128-entry/256B ICDF LUT)
and verify cold-cache rotating pools on GateUp [24576,4096] / Down [4096,12288]."""
import sys,os,json,time,math,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','max_split_size_mb:512')
import numpy as np, torch
from welq.codebooks.col256 import cfg,make_emit,emit_to_half2_u32,emit_half2_to_torch,words_to_packed,rate_n_lut
from welq.quant.codec import Col256Codec
from welq.kernels.col256_gemv import get_gemv_ext
RES=ROOT/'exp_opt/exp_opt115'/'results'; DEV='cuda:0'

def hadmat(n,device=DEV):
    h=torch.ones(1,1)
    while h.shape[0]<n: h=torch.cat([torch.cat([h,h],0),torch.cat([h,-h],0)],1)
    return (h/n**0.5).to(device)
def cos_rel(a,b):
    a=a.float(); b=b.float(); assert a.numel()==b.numel()
    a=a.reshape(-1); b=b.reshape(-1)
    return float((a@b)/(a.norm()*b.norm()+1e-30)),float((a-b).norm()/(b.norm()+1e-30)),float((a-b).abs().max())
def rand_signs(n,rng):
    return torch.from_numpy(rng.choice(np.array([-1.0,1.0],dtype=np.float32),size=n)).to(DEV)
def rand_words(rng,ntr,N,k):
    a=rng.integers(0,1<<31,size=(ntr,N,2*k),dtype=np.int64)
    b=rng.integers(0,1<<31,size=(ntr,N,2*k),dtype=np.int64)
    return (a|(b<<31)).astype(np.uint64)
def main():
    lf=open(RES/'step0_dense2_115.jsonl','w')
    def log(rec):
        lf.write(json.dumps(rec,sort_keys=True)+'\n'); lf.flush(); print(rec,flush=True)
    n_lut=rate_n_lut(2.0); assert n_lut==128
    ext=get_gemv_ext(1024)  # WELQ_LOGN=10 build also contains k=4 LOGN=7 dense fast path
    bpw=2.0; c=cfg(bpw); k=c['k']; L=c['L']; logn=int(round(math.log2(n_lut)))
    codec=Col256Codec(bpw,None,n_lut)
    emit,lut=make_emit(k,L,n_lut)
    assert emit.shape[0]==1<<(L+k)
    lut_t=torch.from_numpy(np.ascontiguousarray(lut).view(np.uint16).copy()).to(DEV)
    had=hadmat(128)
    rng=np.random.default_rng(11501)
    log(dict(kind='meta',bpw=2.0,k=k,L=L,n_lut=n_lut,lut_kb=n_lut*2/1024.0,
             note='Phase-4B 2.0-bpw fast path: k=4 nibble-aligned + 256B/128-entry ICDF LUT (exp110 codebook), 2.5-4.0 keep 2KB/1024-entry'))
    shapes=[('GateUp',24576,4096),('Down',4096,12288)]
    configs=[(W,SK) for W in (4,8) for SK in (1,8,16,32)]
    for sname,M,N in shapes:
        t0=time.time(); ntr=M//256
        words=rand_words(rng,ntr,N,k)
        par=words_to_packed(words,ntr,N,k); pk=torch.from_numpy(par.copy()).to(DEV)
        P=codec.decode_words(torch.from_numpy(words.reshape(-1,2*k).astype(np.int64)).to(DEV))
        U=P.reshape(ntr,N,256).permute(0,2,1).reshape(M,N).contiguous()
        del P; gc.collect(); torch.cuda.empty_cache()
        xrot=torch.randn(N,device=DEV)*0.5; svec=torch.rand(N,device=DEV)*1.5+0.25
        su=torch.rand(M,device=DEV)*1.2+0.4; dout=rand_signs(M,rng)
        yref=((U@(xrot*svec))*su).reshape(-1,128)@had; yref=(yref*su.new_tensor(1.0)).reshape(M); yref=yref*dout
        del U; gc.collect(); torch.cuda.empty_cache()
        pbytes=int(pk.numel()*4); assert pbytes==M*N*bpw/8
        nc=max(2,int(math.ceil(90e6/pbytes))+1)
        copies=[pk.clone() for _ in range(nc)]
        pool_bytes=pbytes*nc
        best=None
        for W,SK in configs:
            y=torch.empty(M,dtype=torch.float32,device=DEV)
            if SK==1:
                ext.launch_dense_multi(pk,su,xrot,svec,dout,y,k,L,logn,lut_t,M,N,W,1)
                torch.cuda.synchronize(); yk=y
                def run(p):
                    ext.launch_dense_multi(p,su,xrot,svec,dout,y,k,L,logn,lut_t,M,N,W,1)
            else:
                pp=torch.empty((SK,M),dtype=torch.float32,device=DEV)
                ext.launch_dense_multi(pk,su,xrot,svec,dout,pp,k,L,logn,lut_t,M,N,W,SK)
                ext.launch_dense_epilogue(pp,su,dout,y,M,SK); torch.cuda.synchronize(); yk=y
                def run(p,pp=pp,SK=SK):
                    ext.launch_dense_multi(p,su,xrot,svec,dout,pp,k,L,logn,lut_t,M,N,W,SK)
                    ext.launch_dense_epilogue(pp,su,dout,y,M,SK)
            cos,rel,mxd=cos_rel(yk,yref); ok=bool(cos>=0.999999 and rel<=1e-5)
            assert ok,(sname,W,SK,cos,rel)
            for i in range(32): run(copies[i%len(copies)])
            torch.cuda.synchronize(); NE=64
            ev0=torch.cuda.Event(enable_timing=True); ev1=torch.cuda.Event(enable_timing=True)
            ev0.record()
            for i in range(NE): run(copies[(i+32)%len(copies)])
            ev1.record(); ev1.synchronize(); us=ev0.elapsed_time(ev1)*1000.0/NE
            gbs=pbytes/(us*1e-6)/1e9
            rec=dict(kind='dense2_config',bpw=2.0,k=k,L=L,n_lut=n_lut,shape=sname,M=M,N=N,W=W,SK=SK,
                     us=round(us,2),eff_GBs=round(gbs,2),payload_bytes=pbytes,pool_bytes=pool_bytes,
                     n_copies=nc,cos=cos,rel_L2=rel,maxdiff=mxd,parity_ok=ok)
            log(rec)
            if best is None or us<best['us']: best=rec
        target=280.0 if sname=='GateUp' else 250.0
        log(dict(kind='dense2_best',**{kk:best[kk] for kk in best if kk!='kind'},target_GBs=target,target_pass=bool(best['eff_GBs']>=target)))
        print('DENSE2',sname,'best W',best['W'],'SK',best['SK'],best['us'],'us',best['eff_GBs'],'GB/s target',target,'PASS',best['eff_GBs']>=target,'%.1fs'%(time.time()-t0),flush=True)
        del pk,copies,yref,y,words,par,su,dout; gc.collect(); torch.cuda.empty_cache()
    lf.close(); print('STEP0 DENSE2 DONE')
if __name__=='__main__': main()
