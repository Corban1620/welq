"""exp114 Step2: multi-BPW dense Col256-Par and fused Top-8 MoE kernel verification/benchmark."""
import sys,os,json,time,math,gc,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','max_split_size_mb:512')
import numpy as np, torch
from welq.codebooks.col256 import BPWS,cfg,make_emit,emit_half2_to_torch,emit_to_half2_u32,words_to_packed
from welq.quant.codec import Col256Codec
from welq.kernels.col256_gemv import get_gemv_ext
EXP=ROOT/'exp_opt/exp_opt114'; RES=EXP/'results'; DEV='cuda:0'

def locked_nlut():
    for l in open(RES/'step1_114.jsonl'):
        r=json.loads(l)
        if r.get('kind')=='lut_lock': return int(r['locked_entries'])
    raise RuntimeError('run step1 first')

def hadmat(n,device=DEV):
    h=torch.ones(1,1)
    while h.shape[0]<n:
        h=torch.cat([torch.cat([h,h],0),torch.cat([h,-h],0)],1)
    return (h/n**0.5).to(device)
_HAD={}
def Had(n):
    if n not in _HAD: _HAD[n]=hadmat(n)
    return _HAD[n]

def had128_vec(z):
    M=z.shape[0]; return (z.reshape(-1,128)@Had(128)).reshape(M)

def cos_rel(a,b):
    a=a.float(); b=b.float()
    assert a.numel()==b.numel(),(a.shape,b.shape)
    a=a.reshape(-1); b=b.reshape(-1)
    cos=float((a@b)/(a.norm()*b.norm()+1e-30))
    rel=float((a-b).norm()/(b.norm()+1e-30))
    return cos,rel,float((a-b).abs().max())

def rand_signs(n,rng,device=DEV):
    return torch.from_numpy(rng.choice(np.array([-1.0,1.0],dtype=np.float32),size=n)).to(device)

def rand_words(rng,ntr,N,k):
    # zeros top bit avoided? full 64-bit random bits via two 32-bit draws
    a=rng.integers(0,1<<31,size=(ntr,N,2*k),dtype=np.int64)
    b=rng.integers(0,1<<31,size=(ntr,N,2*k),dtype=np.int64)
    w=(a|(b<<31)).astype(np.uint64)
    return w

def run_dense(args):
    lu=open(RES/'step2_114.jsonl','w')
    def log(rec):
        lu.write(json.dumps(rec,sort_keys=True)+'\n'); lu.flush(); print(rec,flush=True)
    n_lut=locked_nlut(); ext=get_gemv_ext(n_lut)
    rng=np.random.default_rng(20261216)
    shapes=[('GateUp',24576,4096),('Down',4096,12288)]
    configs=[(W,SK) for W in (4,8) for SK in (1,8,16,32)]
    log(dict(kind='dense_meta',n_lut=n_lut,shapes=shapes,configs=configs,gpu=torch.cuda.get_device_name(0)))
    for bpw in BPWS:
        c=cfg(bpw); k=c['k']; L=c['L']; codec=Col256Codec(bpw,None,n_lut)
        emit,lut=make_emit(k,L,n_lut); em_t=emit_half2_to_torch(emit_to_half2_u32(emit),DEV)
        lut_t=torch.from_numpy(np.ascontiguousarray(lut).view(np.uint16).copy()).to(DEV)
        for sname,M,N in shapes:
            t0=time.time(); ntr=M//256
            words=rand_words(rng,ntr,N,k)
            par=words_to_packed(words,ntr,N,k)
            pk=torch.from_numpy(par.copy()).to(DEV)
            # reference decoded matrix from HIP decode of the codewords (table decoder; independent of dense hash decoder)
            wflat=torch.from_numpy(words.reshape(-1,2*k).astype(np.int64)).to(DEV)
            P=codec.decode_words(wflat)
            U=P.reshape(ntr,N,256).permute(0,2,1).reshape(M,N).contiguous()
            xrot=torch.randn(N,device=DEV); svec=torch.rand(N,device=DEV)*1.5+0.25
            su=torch.rand(M,device=DEV)*1.5+0.25; dout=rand_signs(M,rng)
            xeff=xrot*svec
            z=(U@xeff)*su
            yref=had128_vec(z)*dout
            del U,P,wflat; gc.collect(); torch.cuda.empty_cache()
            pbytes=int(pk.numel()*4)
            assert pbytes==M*N*bpw/8,(pbytes,M,N,bpw)
            # cold-cache rotating >=80MB pool
            nc=max(2,int(math.ceil(90e6/pbytes))+1)
            copies=[pk.clone() for _ in range(nc)]
            pool_bytes=pbytes*len(copies)
            best=None
            for W,SK in configs:
                y=torch.empty(M,dtype=torch.float32,device=DEV)
                if SK==1:
                    ext.launch_dense_multi(pk,su,xrot,svec,dout,y,k,L,int(round(math.log2(n_lut))),lut_t,M,N,W,1)
                    torch.cuda.synchronize(); yk=y
                else:
                    pp=torch.empty((SK,M),dtype=torch.float32,device=DEV)
                    ext.launch_dense_multi(pk,su,xrot,svec,dout,pp,k,L,int(round(math.log2(n_lut))),lut_t,M,N,W,SK)
                    ext.launch_dense_epilogue(pp,su,dout,y,M,SK); torch.cuda.synchronize(); yk=y
                cos,rel,mxd=cos_rel(yk,yref)
                ok=bool(cos>=0.999999 and rel<=1e-5)
                assert ok,(bpw,sname,W,SK,cos,rel)
                # benchmark
                if SK==1:
                    def run(p):
                        ext.launch_dense_multi(p,su,xrot,svec,dout,y,k,L,int(round(math.log2(n_lut))),lut_t,M,N,W,1)
                else:
                    def run(p,pp=pp,SK=SK):
                        ext.launch_dense_multi(p,su,xrot,svec,dout,pp,k,L,int(round(math.log2(n_lut))),lut_t,M,N,W,SK)
                        ext.launch_dense_epilogue(pp,su,dout,y,M,SK)
                for it in range(4): run(copies[it%len(copies)])
                torch.cuda.synchronize(); NE=32
                s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
                s.record()
                for it in range(NE): run(copies[(it+4)%len(copies)])
                e.record(); e.synchronize()
                us=s.elapsed_time(e)*1000.0/NE
                gbs=pbytes/(us*1e-6)/1e9
                rec=dict(kind='dense_config',bpw=bpw,k=k,L=L,n_lut=n_lut,shape=sname,M=M,N=N,W=W,SK=SK,
                    us=round(us,2),eff_GBs=round(gbs,2),payload_bytes=pbytes,pool_bytes=pool_bytes,n_copies=len(copies),
                    cos=cos,rel_L2=rel,maxdiff=mxd,parity_ok=ok)
                log(rec)
                if best is None or us<best['us']: best=rec
            log(dict(kind='dense_best',**{kk:best[kk] for kk in best if kk!='kind'},parity_pass=True))
            del pk,copies,yref,y,words,par,su,dout; gc.collect(); torch.cuda.empty_cache()
            print('DENSE',bpw,sname,'best',best['W'],best['SK'],best['us'],'us',best['eff_GBs'],'GB/s','%.0fs'%(time.time()-t0),flush=True)
        del codec,em_t,lut_t; gc.collect(); torch.cuda.empty_cache()
    lu.close()

def run_moe(args):
    lf=open(RES/'step2_moe_114.jsonl','w')
    def log(rec):
        lf.write(json.dumps(rec,sort_keys=True)+'\n'); lf.flush(); print(rec,flush=True)
    n_lut=locked_nlut(); ext=get_gemv_ext(n_lut); logn=int(round(math.log2(n_lut)))
    rng=np.random.default_rng(20261217)
    # parity buffers
    had2048=Had(2048); had512=Had(512); had128=Had(128)
    log(dict(kind='moe_meta',n_lut=n_lut,gateup_shape=[1024,2048],down_shape=[2048,512],n_experts=256,topk=8,
             n_layers_projection=40,gpu=torch.cuda.get_device_name(0)))
    for bpw in BPWS:
        c=cfg(bpw); k=c['k']; L=c['L']; codec=Col256Codec(bpw,None,n_lut)
        emit,lut=make_emit(k,L,n_lut); lut_t=torch.from_numpy(np.ascontiguousarray(lut).view(np.uint16).copy()).to(DEV)
        # ---- parity on 8-expert random pools ----
        t0=time.time()
        nt_gu=4*2048; nt_dn=8*512
        w_gu=rand_words(rng,8*4,2048,k)   # [32,2048,2k] -> treat ntr_total=32
        w_dn=rand_words(rng,8*8,512,k)    # [64,512,2k]
        par_gu=words_to_packed(w_gu,8*4,2048,k).reshape(8,4,256,32,k)
        par_dn=words_to_packed(w_dn,8*8,512,k).reshape(8,8,64,32,k)
        gu_pack=torch.from_numpy(par_gu.copy()).to(DEV); dn_pack=torch.from_numpy(par_dn.copy()).to(DEV)
        Pgu=codec.decode_words(torch.from_numpy(w_gu.reshape(-1,2*k).astype(np.int64)).to(DEV))
        Ugu=Pgu.reshape(8,4,2048,256).permute(0,1,3,2).reshape(8,1024,2048).contiguous()
        Pdn=codec.decode_words(torch.from_numpy(w_dn.reshape(-1,2*k).astype(np.int64)).to(DEV))
        Udn=Pdn.reshape(8,8,512,256).permute(0,1,3,2).reshape(8,2048,512).contiguous()
        del Pgu,Pdn,w_gu,w_dn,par_gu,par_dn; gc.collect(); torch.cuda.empty_cache()
        gu_su=(torch.rand(8,1024,device=DEV)*1.2+0.4); gu_sv=(torch.rand(8,2048,device=DEV)*1.2+0.4)
        dn_su=(torch.rand(8,2048,device=DEV)*1.2+0.4); dn_sv=(torch.rand(8,512,device=DEV)*1.2+0.4)
        din2048=rand_signs(2048,rng); din512=rand_signs(512,rng)
        dout1024=rand_signs(1024,rng); dout2048=rand_signs(2048,rng)
        x=torch.randn(2048,device=DEV)
        ids=torch.arange(8,dtype=torch.int32,device=DEV)
        wts=torch.softmax(torch.randn(8,device=DEV),-1)
        # reference
        xrot=(x*din2048)@had2048
        yref=torch.zeros(2048,device=DEV)
        for ae in range(8):
            e=ae
            yg=Ugu[e]@(xrot*gu_sv[e]); yg=yg*gu_su[e]; yg=(yg.reshape(8,128)@had128).reshape(1024)*dout1024
            act=torch.nn.functional.silu(yg[:512])*yg[512:1024]
            xr=((act*din512)@had512)*dn_sv[e]
            yd=Udn[e]@xr; yd=yd*dn_su[e]; yd=(yd.reshape(16,128)@had128).reshape(2048)*dout2048
            yref=yref+wts[ae]*yd
        del Ugu,Udn; gc.collect(); torch.cuda.empty_cache()
        xrot_shared=torch.empty(2048,device=DEV); xrot_gu=torch.empty((8,2048),device=DEV)
        y_gu=torch.empty((8,1024),device=DEV); xr_down=torch.empty((8,512),device=DEV)
        y_part=torch.empty((8,2048),device=DEV); y_out=torch.empty(2048,device=DEV)
        parity_ok={}
        for Wg,Wd in [(8,8),(16,8),(8,16),(16,16)]:
            ext.launch_moe_layer(gu_pack,gu_su,gu_sv,dn_pack,dn_su,dn_sv,din2048,din512,dout1024,dout2048,
                lut_t,ids,wts,x,xrot_shared,xrot_gu,y_gu,xr_down,y_part,y_out,k,L,logn,Wg,Wd)
            torch.cuda.synchronize()
            cos,rel,mxd=cos_rel(y_out,yref); ok=bool(cos>=0.999999 and rel<=1e-5)
            assert ok,(bpw,Wg,Wd,cos,rel)
            parity_ok[(Wg,Wd)]=(cos,rel,mxd,ok)
        log(dict(kind='moe_parity',bpw=bpw,k=k,L=L,n_lut=n_lut,parity={f'{a}x{b}':dict(cos=v[0],rel_L2=v[1],maxdiff=v[2],ok=v[3]) for (a,b),v in parity_ok.items()}))
        # ---- full 256-expert rotating pool benchmark ----
        gu_pool=torch.randint(0,2**31-1,size=(256,4,256,32,k),dtype=torch.int32,device=DEV)
        dn_pool=torch.randint(0,2**31-1,size=(256,8,64,32,k),dtype=torch.int32,device=DEV)
        su_gu=torch.rand(256,1024,device=DEV)+0.2; sv_gu=torch.rand(256,2048,device=DEV)+0.2
        su_dn=torch.rand(256,2048,device=DEV)+0.2; sv_dn=torch.rand(256,512,device=DEV)+0.2
        ids_pool=torch.arange(256,dtype=torch.int32,device=DEV).reshape(32,8)
        wts_pool=torch.softmax(torch.randn(32,8,device=DEV),-1)
        active_bytes=8*(1024*2048+2048*512)*bpw/8.0
        pool_bytes=(gu_pool.numel()+dn_pool.numel())*4
        assert pool_bytes>=80e6,(bpw,pool_bytes)
        best=None
        for Wg,Wd in [(8,8),(16,8),(8,16),(16,16)]:
            def run(idx,Wg=Wg,Wd=Wd):
                ext.launch_moe_layer(gu_pool,su_gu,sv_gu,dn_pool,su_dn,sv_dn,din2048,din512,dout1024,dout2048,
                    lut_t,ids_pool[idx%32],wts_pool[idx%32],x,xrot_shared,xrot_gu,y_gu,xr_down,y_part,y_out,k,L,logn,Wg,Wd)
            for i in range(8): run(i)
            torch.cuda.synchronize(); NE=96
            s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
            s.record()
            for i in range(NE): run(i+8)
            e.record(); e.synchronize()
            us=s.elapsed_time(e)*1000.0/NE
            gbs=active_bytes/(us*1e-6)/1e9
            ms_tok=us*40/1000.0; toks=1000.0/ms_tok
            rec=dict(kind='moe_bench',bpw=bpw,k=k,L=L,n_lut=n_lut,W_gu=Wg,W_down=Wd,us_per_layer=round(us,2),
                active_bytes=int(active_bytes),GBs=round(gbs,2),pool_bytes=int(pool_bytes),
                projected_40layer_ms_tok=round(ms_tok,4),projected_tok_s=round(toks,1),
                parity_pass=True,parity=dict(cos=parity_ok[(Wg,Wd)][0],rel_L2=parity_ok[(Wg,Wd)][1]))
            log(rec)
            if best is None or us<best['us_per_layer']: best=rec
        log(dict(kind='moe_best',**{kk:best[kk] for kk in best if kk!='kind'}))
        del gu_pack,dn_pack,gu_pool,dn_pool,gu_su,gu_sv,dn_su,dn_sv,xrot_shared,xrot_gu,y_gu,xr_down,y_part,y_out
        gc.collect(); torch.cuda.empty_cache()
        print('MOE',bpw,'best',best['W_gu'],best['W_down'],best['us_per_layer'],'us',best['GBs'],'GB/s','proj',best['projected_tok_s'],'tok/s','%.0fs'%(time.time()-t0),flush=True)
    lf.close()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--part',default='both',choices=['dense','moe','both'])
    args=ap.parse_args()
    if args.part in ('dense','both'): run_dense(args)
    if args.part in ('moe','both'): run_moe(args)
if __name__=='__main__': main()
