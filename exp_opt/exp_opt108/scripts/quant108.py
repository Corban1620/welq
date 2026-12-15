"""exp106 Col256 quantizer v2: HIP-encode (enc106) + batched-column BCD + GS 1-col LDLQ iter0."""
import sys,os,json,math,time,gc,torch,statistics
sys.path[:0]=['../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from torch.utils.cpp_extension import load as _tload
from diag73 import get_w, sq_metrics, SRC, DEV
from packed85 import build_ctx85, decode_U85
from cslq import quantize as CQ
from fastcore.quantize import bal_H, hscale, rms_rel, PROD8, GAM_R0, codebook
from trellis103 import build_emit
from nh106 import build_nh2d, build_nh4d, build_raw64k
WORK=Path('../exp_opt108/work')
_ENC=None; _EMITS={}
def ENC():
    global _ENC
    if _ENC is None:
        import shutil
        _ENC=_tload(name='enc108ext',sources=[str(Path('scripts/enc108.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(WORK/'extbuildenc108'),verbose=False)
    return _ENC
VARMAP={'V2-L14-NH2D':4,'V2-L12-ICDF':5,'V4-L15-NH4D':7,'V2-L14-Raw64K':4,'V2-L10-2DLUTH':4,'V2-L14-ALU':4,'V4-L15-Hash4D':7,'V2-L14-2DLUTH':4}
def get_emit106(variant,sigma=1.0):
    key=(variant,sigma)
    if key not in _EMITS:
        if variant=='V2-L14-NH2D':
            emit,_=build_nh2d(sigma=sigma)
            meta=dict(L=10,k=4,V=2,Wbits=14)
        elif variant=='V4-L15-NH4D':
            emit,_=build_nh4d(sigma=sigma)
            meta=dict(L=7,k=8,V=4,Wbits=15)
        elif variant=='V2-L10-2DLUTH':
            _d=torch.load('../exp_opt106/work/nh_luts106.pt',weights_only=False,map_location='cpu')
            _lut=_d['lut2d'].astype(np.float32)
            _W=np.arange(16384,dtype=np.int64)
            _h=(_W.astype(np.uint64)*np.uint64(0x2C1B3C6D))&np.uint64(0xFFFFFFFF); _h=_h^(_h>>np.uint64(16))
            _idx=((_h>>np.uint64(20))&np.uint64(0xFFF)).astype(np.int64); _s2=((_h>>np.uint64(18))&np.uint64(3)).astype(np.int64)
            _s0=np.where((_s2&1),-1.0,1.0).astype(np.float32); _s1=np.where((_s2>>1)&1,-1.0,1.0).astype(np.float32)
            emit=np.stack([_s0*_lut[_idx,0],_s1*_lut[_idx,1]],axis=1).astype(np.float32)
            meta=dict(L=10,k=4,V=2,Wbits=14)
        elif variant=='V2-L14-ALU':
            from al108 import emit_alu
            emit=emit_alu(4)
            meta=dict(L=10,k=4,V=2,Wbits=14)
        elif variant=='V4-L15-Hash4D':
            from al108 import emit_hash4d
            _lut4d=torch.load('../exp_opt103/work/trellis_lut4d103.pt',weights_only=False,map_location='cpu')['lut4d']
            emit=emit_hash4d(7,_lut4d)
            meta=dict(L=7,k=8,V=4,Wbits=15)
        elif variant=='V2-L14-2DLUTH':
            _d=torch.load('../exp_opt106/work/nh_luts106.pt',weights_only=False,map_location='cpu')
            _lut=_d['lut2d'].astype(np.float32)
            _W=np.arange(16384,dtype=np.int64)
            _h=(_W.astype(np.uint64)*np.uint64(0x2C1B3C6D))&np.uint64(0xFFFFFFFF); _h=_h^(_h>>np.uint64(16))
            _idx=((_h>>np.uint64(20))&np.uint64(0xFFF)).astype(np.int64); _s2=((_h>>np.uint64(18))&np.uint64(3)).astype(np.int64)
            _s0=np.where((_s2&1),-1.0,1.0).astype(np.float32); _s1=np.where((_s2>>1)&1,-1.0,1.0).astype(np.float32)
            emit=np.stack([_s0*_lut[_idx,0],_s1*_lut[_idx,1]],axis=1).astype(np.float32)
            meta=dict(L=10,k=4,V=2,Wbits=14)
        elif variant=='V2-L14-Raw64K':
            emit,_lut=build_raw64k()
            meta=dict(L=10,k=4,V=2,Wbits=14)
        elif variant=='V2-L12-ICDF':
            emit,meta=build_emit('V2-L14-ICDF',None,None)
            # rebuild with L=8 (Wbits=12): emit table truncated rows recomputed
            nd=statistics.NormalDist()
            mag=np.array([nd.inv_cdf(0.5+(j+0.5)/256.0) for j in range(128)],dtype=np.float32).astype(np.float16).astype(np.float32)
            W=np.arange(4096,dtype=np.int64)
            h=(W*0x2C1B3C6D)&0xFFFFFFFF; h=h^(h>>16)
            b0=(h>>24).astype(np.int64); b1=((h>>16)&255).astype(np.int64)
            w0=np.where((b0>>7)&1,-1.0,1.0).astype(np.float32)*mag[b0&127]
            w1=np.where((b1>>7)&1,-1.0,1.0).astype(np.float32)*mag[b1&127]
            emit=np.stack([w0,w1],axis=1).astype(np.float32); meta=dict(L=8,k=4,V=2,Wbits=12)
        else: raise ValueError(variant)
        _EMITS[key]=(torch.from_numpy(np.ascontiguousarray(emit)).to(DEV),meta,emit)
    return _EMITS[key]
@torch.no_grad()
def encode_tiles106(Xt,variant,Delta,sigma=1.0,weights=None):
    """Xt [B,256] -> points [B,256] (Delta-scaled), words [B,8]."""
    emit_t,meta,emit_np=get_emit106(variant,sigma)
    ext=ENC()
    B=Xt.shape[0]
    words=torch.empty((B,8),dtype=torch.int64,device=DEV)
    Wt=weights if weights is not None else torch.empty(0,dtype=torch.float32,device=DEV)
    ext.launch_viterbi((Xt/Delta).contiguous(),emit_t,Wt,words,VARMAP[variant])
    P=torch.empty((B,256),dtype=torch.float32,device=DEV)
    ext.launch_decode_tiles(words,emit_t,P,VARMAP[variant])
    return P*Delta,words
@torch.no_grad()
def encode_cols106(Y,su2,variant,Delta,sigma=1.0):
    """Y [M] one column -> points [M], words [M/256,8]."""
    M=Y.shape[0]
    Xt=(Y/Delta).reshape(-1,256).contiguous()
    Wt=su2.reshape(-1,256).contiguous() if su2 is not None else None
    P,w=encode_tiles106(Xt,variant,1.0,sigma,weights=Wt)
    return (P*Delta).reshape(M),w
@torch.no_grad()
def iter0_col256_106(U,H_it,variant,Delta,su_row,sigma=1.0,bsub=64):
    M,N=U.shape
    L=CQ.block_ldl(H_it,bsub)
    su2=(su_row.float()**2)
    V=torch.zeros_like(U)
    for b1 in range(N,0,-bsub):
        b0=max(0,b1-bsub)
        text=U[:,b0:b1].clone()
        if b1<N:
            text=text+(U[:,b1:]-V[:,b1:])@L[b1:,b0:b1]
        for i in range(b1-1,b0-1,-1):
            t=text[:,i-b0].clone()
            if i+1<b1:
                e=text[:,i+1-b0:b1-b0]-V[:,i+1:b1]
                t=t+e@L[i+1:b1,i]
            Pv,_w=encode_cols106(t,su2,variant,Delta,sigma)
            V[:,i]=Pv
    return V
@torch.no_grad()
def bcd_batched(U_star,H_rot,M_rms,h_scale,V0,su_eff,ctx,W_hf,variant,Delta,gammas,bpar=16,sigma=1.0,rms_limit=0.335):
    t00=time.time()
    M,N=U_star.shape
    su2=(su_eff.float()**2)
    Wnorm=float(W_hf.float().square().mean().sqrt()); WhfG=W_hf.float().to(DEV)
    def rms_now(Vv):
        Wh=decode_U85(Vv,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],4096,128)
        r=float(((Wh-WhfG)**2).mean().sqrt()/Wnorm); del Wh; return r
    V=V0.clone(); hist=[]
    nt=M//256
    for ps,gamma in enumerate(gammas):
        prev_rms=rms_now(V)
        H_reg=H_rot+gamma*h_scale*M_rms
        G=(V-U_star)@H_reg
        J0=float(((V-U_star)*G).sum())
        Vprev=V.clone()
        for b1 in range(N,0,-64):
            b0=max(0,b1-64)
            # sub-blocks right-to-left within block
            for s1 in range(b1,b0,-bpar):
                s0=max(b0,s1-bpar)
                cols=list(range(s0,s1))
                # targets per col (Jacobi within sub-block using current G)
                Ysub=V[:,s0:s1]-G[:,s0:s1]/H_reg.diagonal()[s0:s1].unsqueeze(0).clamp_min(1e-12)
                # batched encode: tiles [(M/256)*Bpar, 256]
                Bpar=s1-s0
                Xt=(Ysub/Delta).permute(1,0).reshape(-1,256).contiguous()
                emit_t,meta,_=get_emit106(variant,sigma)
                ext=ENC()
                words=torch.empty((Xt.shape[0],8),dtype=torch.int64,device=DEV)
                Wt=su2.reshape(nt,256).repeat(Bpar,1).contiguous()
                ext.launch_viterbi(Xt,emit_t,Wt,words,VARMAP[variant])
                P=torch.empty((Xt.shape[0],256),dtype=torch.float32,device=DEV)
                ext.launch_decode_tiles(words,emit_t,P,VARMAP[variant])
                Pc=(P*Delta).reshape(Bpar,nt,256).permute(1,2,0).reshape(M,Bpar)
                # per-row exact block delta with frozen G (sub-block coupling via H_sub)
                dQ=Pc-V[:,s0:s1]
                Hsub=H_reg[s0:s1,s0:s1]
                dJ=((dQ@Hsub)*dQ).sum(-1)+2*(dQ*G[:,s0:s1]).sum(-1)
                acc=(dJ<0)
                dch=torch.where(acc.unsqueeze(-1),dQ,torch.zeros_like(dQ))
                V[:,s0:s1]=V[:,s0:s1]+dch
                G-=dch@H_reg[s0:s1,:]
        r_after=rms_now(V)
        J1=float(((V-U_star)*G).sum())
        hist.append(dict(pass_=ps,gamma=float(gamma),rms_after=round(r_after,4),prev_rms=round(prev_rms,4),J0=J0,J1=J1,mono_ok=bool(J1<=J0*(1+1e-9)+1e-6)))
        if r_after>max(rms_limit,prev_rms) or J1>J0*(1+1e-9)+1e-6:
            V=Vprev; hist[-1]['reverted']=True; break
    return V,hist,round(time.time()-t00,1)
@torch.no_grad()
def iter0_micro(U_star,H_it,variant,Delta,su_row,sigma=1.0,Bld=1,bsub=64):
    """Micro-block LDLQ-Viterbi: GS across 64-col blocks; within each Bld micro-block, 2 Jacobi rounds."""
    M,N=U_star.shape
    L=CQ.block_ldl(H_it,bsub)
    su2=(su_row.float()**2)
    V=torch.zeros_like(U_star)
    if Bld==1:
        return iter0_col256_106(U_star,H_it,variant,Delta,su_row,sigma)
    for b1 in range(N,0,-bsub):
        b0=max(0,b1-bsub)
        text=U_star[:,b0:b1].clone()
        if b1<N:
            text=text+(U_star[:,b1:]-V[:,b1:])@L[b1:,b0:b1]
        # micro-blocks right-to-left within this 64-block
        for m1 in range(b1,b0,-Bld):
            m0=max(b0,m1-Bld)
            tmb=text[:,m0-b0:m1-b0].clone()
            # round 0: encode tmb batched
            Pv,_w=encode_cols_batched(tmb,su2,variant,Delta,sigma)
            # round 1: within-micro compensation from round0
            Lmb=L[m0:m1,m0:m1]
            strict=torch.tril(Lmb,-1)
            t1=tmb+(tmb-Pv)@strict
            Pv,_w=encode_cols_batched(t1,su2,variant,Delta,sigma)
            V[:,m0:m1]=Pv
            # cross-micro compensation for remaining cols in block
            if m0>b0:
                text[:,:m0-b0]+= (tmb-Pv)@L[m0:m1,b0:m0]
    return V
@torch.no_grad()
def encode_cols_batched(Ycols,su2,variant,Delta,sigma=1.0):
    """Ycols [M,B] -> points [M,B] via one HIP encode launch over (M/256)*B tiles."""
    M,B=Ycols.shape; nt=M//256
    Xt=(Ycols/Delta).permute(1,0).reshape(-1,256).contiguous()
    Wt=su2.reshape(nt,256).repeat(B,1).contiguous() if su2 is not None else None
    P,w=encode_tiles106(Xt,variant,1.0,sigma,weights=Wt)
    return (P*Delta).reshape(B,nt,256).permute(1,0,2).reshape(M,B),w
@torch.no_grad()
def quantize_108_module(key,Hraw,variant,bld=1,bpar=16,gammas=GAM_R0,sigma=1.0,mult=1.04,cap=0.328,iter0_only=False):
    t00=time.time()
    C=codebook(); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    Whf=get_w(SRC,key).float(); M,N=Whf.shape
    Hc=bal_H(Hraw,0.65)
    ctx=build_ctx85(Whf,Hc,Cf,blk=4096,sinkhorn=True,dc_mode='off',blk_out=128)
    Dc_use=ctx['Dc']; hs=hscale(ctx)
    su_eff=(ctx['su']*crms*PROD8*mult).half().float(); U=ctx['W_rot']/su_eff[:,None]
    beta0={'V2-L14-NH2D':1.0,'V2-L12-ICDF':1.0,'V4-L15-NH4D':0.8533,'V2-L14-Raw64K':1.0402,'V2-L10-2DLUTH':1.0,'V2-L14-ALU':1.0,'V4-L15-Hash4D':0.85,'V2-L14-2DLUTH':0.85}[variant]
    # Delta sweep on subsample columns (Euclidean)
    cols=torch.arange(0,N,32,device=DEV)
    sub=U[:,cols].reshape(-1,256)
    bestD=None
    for md_ in (0.55,0.7,0.85,1.0,1.15,1.3):
        Dc=beta0*md_
        P,_w=encode_tiles106(sub,variant,Dc,sigma)
        mse=float(((sub-P)**2).mean())
        if bestD is None or mse<bestD[0]: bestD=(mse,Dc)
    Delta=bestD[1]
    damp_star=None; chosen=None; iter0_rms=None
    t_it=time.time()
    for damp in (0.05,0.10,0.15,0.20,0.28,0.38,0.50):
        H_it=ctx['H_rot']+damp*hs*ctx['M_rms']
        V0=iter0_micro(U,H_it,variant,Delta,su_eff,sigma,Bld=bld)
        Wd=decode_U85(V0,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
        r_=rms_rel(Wd,Whf); del Wd
        if damp_star is None and r_<=cap:
            damp_star=damp; chosen=V0; iter0_rms=r_; break
    if chosen is None:
        damp_star=0.50
        H_it=ctx['H_rot']+damp_star*hs*ctx['M_rms']
        V0=iter0_micro(U,H_it,variant,Delta,su_eff,sigma,Bld=bld)
        Wd=decode_U85(V0,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
        iter0_rms=rms_rel(Wd,Whf); del Wd; chosen=V0
    V0=chosen
    iter0_s=round(time.time()-t_it,1)
    W_iter0=decode_U85(V0,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).to(torch.bfloat16).cpu()
    rlim=min(0.348,max(0.335,iter0_rms+0.005))
    if iter0_only:
        V2=V0.clone(); bcd_sec=0.0
    else:
        V2,hist,bcd_sec=bcd_batched(U,ctx['H_rot'],ctx['M_rms'],hs,V0,su_eff,ctx,Whf,variant,Delta,gammas=gammas,bpar=bpar,sigma=sigma,rms_limit=rlim)
    su_final=su_eff
    H_reg=ctx['H_rot']+GAM_R0[-1]*hs*ctx['M_rms']
    num=((ctx['W_rot']@H_reg)*V2).sum(-1); den=((V2@H_reg)*V2).sum(-1)+1e-12
    su_new=(num/den).half().float()
    W0_2=decode_U85(V2,su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
    W1_2=decode_U85(V2,su_new,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
    refit=False
    if sq_metrics(Whf,W1_2,Hraw)['sqnr']>sq_metrics(Whf,W0_2,Hraw)['sqnr'] and rms_rel(W1_2,Whf)<=rlim:
        su_final=su_new; refit=True
    del W0_2,W1_2
    su2=(su_eff.float()**2)
    Vrec=torch.empty_like(V2)
    for j in range(N):
        Pv,_w=encode_cols106(V2[:,j],su2,variant,Delta,sigma)
        Vrec[:,j]=Pv
    biterr=float((Vrec.float()-V2.float()).abs().max())
    W_unp=decode_U85(Vrec.float(),su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).to(torch.bfloat16)
    W_bcd=decode_U85(V2,su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128)
    parity=float((W_unp.float().cpu()-W_bcd.cpu()).abs().max())
    stats=dict(Delta_star=float(Delta),damp_star=damp_star,iter0_s=iter0_s,iter0_rms=round(iter0_rms,4),bcd_sec=bcd_sec,
               bit_error=biterr,parity=parity,refit_accept=bool(refit),rlim_used=rlim,
               rms=round(rms_rel(W_unp.float().cpu(),Whf),4),maxd=round(float((W_unp.float().cpu()-Whf).abs().max()),4),
               solve_s=round(time.time()-t00,1))
    out=dict(W=W_unp.cpu(),W_iter0=W_iter0,su=su_final.half().cpu(),sv=ctx['sv'].half().cpu(),stats=stats,Whf_cpu=Whf)
    del ctx,V0,V2,Vrec,W_unp,W_bcd; gc.collect(); torch.cuda.empty_cache()
    return out
