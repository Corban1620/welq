"""exp124 Step1: native gemv_col256.hip parity + cold-cache speed for new TB/new-L/
fractional rates (dense GateUp/Down + fused Top-8 MoE)."""
import sys, os, json, time, math, gc, argparse
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3'); sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'exp_opt/exp_opt114/scripts'))
import numpy as np, torch
from welq.codebooks.col256 import (cfg, make_emit, emit_half2_to_torch, emit_to_half2_u32,
    words_to_packed, packed_to_words, words_to_packed_frac, packed_to_words_frac)
from welq.quant.codec import Col256Codec
from welq.kernels.col256_gemv import get_gemv_ext
from step2_dense_moe_114 import had128_vec, Had, cos_rel, rand_signs
EXP=ROOT/'exp_opt/exp_opt124'; WORK=EXP/'work'; RES=EXP/'results'; DEV='cuda:0'
VB='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt124_work/extbuild_viterbi124'
GB='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt124_work'
def log(rec):
    with open(RES/'step1_gemv124.jsonl','a') as f: f.write(json.dumps(rec,sort_keys=True)+'\n')
    print(json.dumps(rec,sort_keys=True),flush=True)
def cfglist():
    return [
      dict(name='1.5_L11_TB',bpw=1.5,k=3,k2=0,L=11,n_lut=1024,tb=2),
      dict(name='2.0_L10_TB',bpw=2.0,k=4,k2=0,L=10,n_lut=1024,tb=2),
      dict(name='2.0_L10_TB_lut128',bpw=2.0,k=4,k2=0,L=10,n_lut=128,tb=2),
      dict(name='2.0_L12_TB',bpw=2.0,k=4,k2=0,L=12,n_lut=1024,tb=2),
      dict(name='2.25_L10_TB',bpw=2.25,k=4,k2=5,L=10,n_lut=1024,tb=2),
      dict(name='2.5_L10_TB',bpw=2.5,k=5,k2=0,L=10,n_lut=1024,tb=2),
      dict(name='2.75_L10_TB',bpw=2.75,k=5,k2=6,L=10,n_lut=1024,tb=2),
      dict(name='3.0_L9_TB',bpw=3.0,k=6,k2=0,L=9,n_lut=1024,tb=2),
      dict(name='4.0_L9_TB',bpw=4.0,k=8,k2=0,L=9,n_lut=1024,tb=2),
    ]
def rand_words(rng,ntr,N,NW):
    a=rng.integers(0,1<<31,size=(ntr,N,NW),dtype=np.int64)
    b=rng.integers(0,1<<31,size=(ntr,N,NW),dtype=np.int64)
    return ((a|(b<<31)).astype(np.uint64))
def pack_words(words,ntr,N,k,k2):
    if k2>0:
        p=words_to_packed_frac(words,ntr,N,k,k2)
    else:
        p=words_to_packed(words,ntr,N,k)
    return p
def unpack_words(packed,ntr,N,k,k2):
    if k2>0: return packed_to_words_frac(packed,ntr,N,k,k2)
    return packed_to_words(packed,ntr,N,k)
def run_dense(exts):
    rng=np.random.default_rng(20261216)
    shapes=[('GateUp',24576,4096),('Down',4096,12288)]
    for ci,c in enumerate(cfglist()):
        k,k2,L,nl,tb=c['k'],c['k2'],c['L'],c['n_lut'],c['tb']
        codec=Col256Codec(c['bpw'],L,n_lut=nl,build_dir=VB,tb_mode=tb)
        NW=2*k if k2==0 else (9 if (k,k2)==(4,5) else 11)
        emit,lut=make_emit(k2 if k2>0 else k, L, nl)
        em_t=emit_half2_to_torch(emit_to_half2_u32(emit),DEV)
        lut_t=torch.from_numpy(np.ascontiguousarray(lut).view(np.uint16).copy()).to(DEV)
        ext=exts[nl]
        logn=int(round(math.log2(nl)))
        for sname,M,N in shapes:
            t0=time.time(); ntr=M//256
            words=rand_words(rng,ntr,N,NW)
            par=pack_words(words,ntr,N,k,k2)
            pk_t=torch.from_numpy(par.copy())
            if pk_t.dtype in (torch.uint16,): pk_dev=pk_t.to(DEV)
            else: pk_dev=pk_t.to(DEV)
            # reference: exact codec decode from words
            wflat=torch.from_numpy(np.ascontiguousarray(words.reshape(-1,NW)).view(np.int64)).to(DEV)
            P=codec.decode_words(wflat,tb_mode=tb)
            U=P.reshape(ntr,N,256).permute(0,2,1).reshape(M,N).contiguous()
            xrot=torch.randn(N,device=DEV); svec=torch.rand(N,device=DEV)*1.5+0.25
            su=torch.rand(M,device=DEV)*1.5+0.25; dout=rand_signs(M,rng)
            yref=had128_vec((U@(xrot*svec))*su)*dout
            del U,P,wflat; gc.collect(); torch.cuda.empty_cache()
            pbytes=int(par.nbytes)
            assert pbytes==M*N*c['bpw']/8,(c['bpw'],pbytes,M,N)
            nc=max(2,int(math.ceil(95e6/pbytes))+1)
            copies=[pk_dev.clone() for _ in range(nc)]
            pool_bytes=pbytes*len(copies)
            best=None; parity=None
            combos=[(8,1),(8,8),(8,16),(16,1),(16,8),(16,16)]
            for W,SK in combos:
                y=torch.empty(M,dtype=torch.float32,device=DEV)
                if SK==1:
                    ext.launch_dense_multi_tb(pk_dev,su,xrot,svec,dout,y,k,k2,L,logn,lut_t,M,N,W,1,tb)
                    torch.cuda.synchronize(); yk=y
                else:
                    pp=torch.empty((SK,M),dtype=torch.float32,device=DEV)
                    ext.launch_dense_multi_tb(pk_dev,su,xrot,svec,dout,pp,k,k2,L,logn,lut_t,M,N,W,SK,tb)
                    ext.launch_dense_epilogue(pp,su,dout,y,M,SK); torch.cuda.synchronize(); yk=y
                cos,rel,mxd=cos_rel(yk,yref); ok=bool(cos>=0.999999 and rel<=1e-5)
                if parity is None: parity=(cos,rel,mxd,ok)
                if not ok:
                    log(dict(kind='dense_parity_fail',cfg=c['name'],shape=sname,W=W,SK=SK,cos=cos,rel_L2=rel,maxdiff=mxd))
                    assert ok,(c['name'],sname,W,SK,cos,rel)
                if SK==1:
                    def run(p,pp=None):
                        ext.launch_dense_multi_tb(p,su,xrot,svec,dout,y,k,k2,L,logn,lut_t,M,N,W,1,tb)
                else:
                    def run(p,pp=pp,SK=SK):
                        ext.launch_dense_multi_tb(p,su,xrot,svec,dout,pp,k,k2,L,logn,lut_t,M,N,W,SK,tb)
                        ext.launch_dense_epilogue(pp,su,dout,y,M,SK)
                for it in range(3): run(copies[it%len(copies)])
                torch.cuda.synchronize(); NE=24
                st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
                st.record()
                for it in range(NE): run(copies[(it+3)%len(copies)])
                en.record(); en.synchronize()
                us=st.elapsed_time(en)*1000.0/NE
                gbs=pbytes/(us*1e-6)/1e9
                rec=dict(kind='dense124',cfg=c['name'],bpw=c['bpw'],k=k,k2=k2,L=L,n_lut=nl,tb=tb,shape=sname,
                         M=M,N=N,W=W,SK=SK,us=round(us,2),eff_GBs=round(gbs,2),payload_bytes=pbytes,
                         pool_bytes=pool_bytes,cos=cos,rel_L2=rel,maxdiff=mxd,parity_ok=ok)
                if best is None or us<best['us']: best=rec
            log(dict(best,kind='dense124_best'))
            del copies,pk_dev,yref,su,dout,par,words; gc.collect(); torch.cuda.empty_cache()
        print('DENSE',c['name'],'%.0fs'%(time.time()-t0),flush=True)
        del codec,em_t,lut_t; gc.collect(); torch.cuda.empty_cache()
def run_moe(exts):
    rng=np.random.default_rng(20261217); had2048=Had(2048); had512=Had(512); had128=Had(128)
    for ci,c in enumerate(cfglist()):
        k,k2,L,nl,tb=c['k'],c['k2'],c['L'],c['n_lut'],c['tb']
        codec=Col256Codec(c['bpw'],L,n_lut=nl,build_dir=VB,tb_mode=tb)
        NW=2*k if k2==0 else (9 if (k,k2)==(4,5) else 11)
        emit,lut=make_emit(k2 if k2>0 else k, L, nl)
        lut_t=torch.from_numpy(np.ascontiguousarray(lut).view(np.uint16).copy()).to(DEV)
        ext=exts[nl]; logn=int(round(math.log2(nl)))
        # random words for 8 experts gateup/down
        w_gu=rand_words(rng,8*4,2048,NW); w_dn=rand_words(rng,8*8,512,NW)
        par_gu=pack_words(w_gu,8*4,2048,k,k2).reshape(8,4,256,32,-1)
        par_dn=pack_words(w_dn,8*8,512,k,k2).reshape(8,8,64,32,-1)
        gu_pack=torch.from_numpy(par_gu.copy()).to(DEV); dn_pack=torch.from_numpy(par_dn.copy()).to(DEV)
        Pgu=codec.decode_words(torch.from_numpy(np.ascontiguousarray(w_gu.reshape(-1,NW)).view(np.int64)).to(DEV),tb_mode=tb)
        Ugu=Pgu.reshape(8,4,2048,256).permute(0,1,3,2).reshape(8,1024,2048).contiguous()
        Pdn=codec.decode_words(torch.from_numpy(np.ascontiguousarray(w_dn.reshape(-1,NW)).view(np.int64)).to(DEV),tb_mode=tb)
        Udn=Pdn.reshape(8,8,512,256).permute(0,1,3,2).reshape(8,2048,512).contiguous()
        del Pgu,Pdn,w_gu,w_dn,par_gu,par_dn; gc.collect(); torch.cuda.empty_cache()
        gu_su=torch.rand(8,1024,device=DEV)*1.2+0.4; gu_sv=torch.rand(8,2048,device=DEV)*1.2+0.4
        dn_su=torch.rand(8,2048,device=DEV)*1.2+0.4; dn_sv=torch.rand(8,512,device=DEV)*1.2+0.4
        din2048=rand_signs(2048,rng); din512=rand_signs(512,rng); dout1024=rand_signs(1024,rng); dout2048=rand_signs(2048,rng)
        x=torch.randn(2048,device=DEV); ids=torch.arange(8,dtype=torch.int32,device=DEV)
        wts=torch.softmax(torch.randn(8,device=DEV),-1)
        xrot=(x*din2048)@had2048; yref=torch.zeros(2048,device=DEV)
        for ae in range(8):
            yg=Ugu[ae]@(xrot*gu_sv[ae]); yg=yg*gu_su[ae]; yg=(yg.reshape(8,128)@had128).reshape(1024)*dout1024
            act=torch.nn.functional.silu(yg[:512])*yg[512:1024]
            xr=((act*din512)@had512)*dn_sv[ae]
            yd=Udn[ae]@xr; yd=yd*dn_su[ae]; yd=(yd.reshape(16,128)@had128).reshape(2048)*dout2048
            yref=yref+wts[ae]*yd
        del Ugu,Udn; gc.collect(); torch.cuda.empty_cache()
        xrot_shared=torch.empty(2048,device=DEV); xrot_gu=torch.empty((8,2048),device=DEV)
        y_gu=torch.empty((8,1024),device=DEV); xr_down=torch.empty((8,512),device=DEV)
        y_part=torch.empty((8,2048),device=DEV); y_out=torch.empty(2048,device=DEV)
        parity=None
        for Wg,Wd in [(8,8),(16,8),(8,16),(16,16)]:
            ext.launch_moe_layer_tb(gu_pack,gu_su,gu_sv,dn_pack,dn_su,dn_sv,din2048,din512,dout1024,dout2048,
                lut_t,ids,wts,x,xrot_shared,xrot_gu,y_gu,xr_down,y_part,y_out,k,k2,L,logn,Wg,Wd,tb)
            torch.cuda.synchronize()
            cos,rel,mxd=cos_rel(y_out,yref); ok=bool(cos>=0.999999 and rel<=1e-5)
            if parity is None: parity=(cos,rel,mxd,ok)
            assert ok,(c['name'],Wg,Wd,cos,rel)
        log(dict(kind='moe_parity124',cfg=c['name'],bpw=c['bpw'],k=k,k2=k2,L=L,n_lut=nl,tb=tb,
                 cos=parity[0],rel_L2=parity[1],maxdiff=parity[2],parity_ok=parity[3]))
        # speed pool
        if k2>0:
            nw16=9 if (k,k2)==(4,5) else 11
            gu_pool=torch.randint(0,65536,size=(256,4,256,32,nw16),dtype=torch.int32,device=DEV).to(torch.uint16)
            dn_pool=torch.randint(0,65536,size=(256,8,64,32,nw16),dtype=torch.int32,device=DEV).to(torch.uint16)
        else:
            gu_pool=torch.randint(0,2**31-1,size=(256,4,256,32,k),dtype=torch.int32,device=DEV)
            dn_pool=torch.randint(0,2**31-1,size=(256,8,64,32,k),dtype=torch.int32,device=DEV)
        su_gu=torch.rand(256,1024,device=DEV)+0.2; sv_gu=torch.rand(256,2048,device=DEV)+0.2
        su_dn=torch.rand(256,2048,device=DEV)+0.2; sv_dn=torch.rand(256,512,device=DEV)+0.2
        ids_pool=torch.arange(256,dtype=torch.int32,device=DEV).reshape(32,8)
        wts_pool=torch.softmax(torch.randn(32,8,device=DEV),-1)
        active_bytes=8*(1024*2048+2048*512)*c['bpw']/8.0
        pool_bytes=(gu_pool.numel()+dn_pool.numel())*2
        best=None
        for Wg,Wd in [(8,8),(16,8),(8,16),(16,16)]:
            def run(idx,Wg=Wg,Wd=Wd):
                ext.launch_moe_layer_tb(gu_pool,su_gu,sv_gu,dn_pool,su_dn,sv_dn,din2048,din512,dout1024,dout2048,
                    lut_t,ids_pool[idx%32],wts_pool[idx%32],x,xrot_shared,xrot_gu,y_gu,xr_down,y_part,y_out,k,k2,L,logn,Wg,Wd,tb)
            for i in range(8): run(i)
            torch.cuda.synchronize(); NE=64
            st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
            st.record()
            for i in range(NE): run(i+8)
            en.record(); en.enforce_availability() if hasattr(en,'enforce_availability') else None; en.synchronize()
            us=st.elapsed_time(en)*1000.0/NE
            gbs=active_bytes/(us*1e-6)/1e9
            rec=dict(kind='moe124_best',cfg=c['name'],bpw=c['bpw'],k=k,k2=k2,L=L,n_lut=nl,tb=tb,W_gu=Wg,W_down=Wd,
                     us_per_layer=round(us,2),GBs=round(gbs,2),active_bytes=int(active_bytes),pool_bytes=int(pool_bytes),
                     parity_ok=True,projected_tok_s=round(1000.0/us*1000.0,1),projected_40layer_ms_tok=round(us*40/1000.0,3))
            if best is None or us<best['us_per_layer']: best=rec
        log(best)
        del gu_pool,dn_pool,gu_pack,dn_pack,xrot_shared,xrot_gu,y_gu,xr_down,y_part,y_out,su_gu,sv_gu,su_dn,sv_dn; gc.collect(); torch.cuda.empty_cache()
        print('MOE',c['name'],'best',best['us_per_layer'],'us',best['GBs'],'GB/s',flush=True)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--part',default='all'); args=ap.parse_args()
    lp=RES/'step1_gemv124.jsonl'
    if args.part=='all' and lp.exists(): lp.unlink()
    bd10=f'{GB}/extbuild_gemv124_logn10'; bd7=f'{GB}/extbuild_gemv124_logn7'
    exts={1024:get_gemv_ext(1024,build_dir=bd10),128:get_gemv_ext(128,build_dir=bd7)}
    t0=time.time()
    if args.part in ('all','dense'): run_dense(exts)
    if args.part in ('all','moe'): run_moe(exts)
    log(dict(kind='done124',part=args.part,wall_s=round(time.time()-t0,1)))
if __name__=='__main__': main()
