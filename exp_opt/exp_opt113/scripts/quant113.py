"""exp113 copy of exp111 Col256 quantizer with post-BCD su_eff scaling modes: HIP-encode (enc106) + batched-column BCD + GS 1-col LDLQ iter0."""
import sys,os,json,math,time,gc,torch,statistics
sys.path[:0]=['../exp_opt113/scripts','../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from torch.utils.cpp_extension import load as _tload
from diag73 import get_w, sq_metrics, SRC, DEV
from packed85 import build_ctx85, decode_U85
from cslq import quantize as CQ
from fastcore.quantize import bal_H, hscale, rms_rel, PROD8, GAM_R0, codebook
from trellis103 import build_emit
from codebooks110 import build_luts, make_emit, emit_transposed_v2, emit_transposed_v4_L16
WORK=Path('../exp_opt110/work')
_ENC=None; _EMITS={}
def ENC():
    global _ENC
    if _ENC is None:
        _ENC=_tload(name='enc110ext',sources=[str(Path('../exp_opt110/scripts/enc110.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(Path('../exp_opt110/work/extbuildenc110')),verbose=False)
    return _ENC
VARIANTS=('V2-L14-ICDF','V2-L14-2DLUT-KM','V2-L15-2DLUT-KM','V2-L16-2DLUT-KM','V4-L16-KMeans4D','V4-L16-ICDF4')
def get_emit110(variant):
    key=(variant,)
    if key not in _EMITS:
        emit_np,meta,lut=make_emit(variant)
        emit_t=torch.from_numpy(np.ascontiguousarray(emit_np)).to(DEV)
        T2=None; T4=None
        if variant in ('V2-L15-2DLUT-KM','V2-L16-2DLUT-KM'):
            T2np=emit_transposed_v2(emit_np,meta['L'])
            T2=torch.from_numpy(T2np.copy()).to(DEV)
        elif variant.startswith('V4-L16'):
            T4np=emit_transposed_v4_L16(emit_np)
            T4u64=np.ascontiguousarray(T4np).view(np.uint64).reshape(256,256)
            T4=torch.from_numpy(T4u64.copy()).to(DEV)
        _EMITS[key]=(emit_t,meta,emit_np,T2,T4)
    return _EMITS[key]
@torch.no_grad()
def encode_points110(Xt,variant,weights=None):
    emit_t,meta,emit_np,T2,T4=get_emit110(variant)
    ext=ENC(); B=Xt.shape[0]
    words=torch.empty((B,8),dtype=torch.int64,device=DEV)
    Wt=weights if weights is not None else torch.empty(0,dtype=torch.float32,device=DEV)
    dcode=None
    if variant in ('V2-L14-ICDF','V2-L14-2DLUT-KM'):
        ext.launch_viterbi(Xt.contiguous(),emit_t,Wt,words,4); dcode=4
    elif variant=='V2-L15-2DLUT-KM':
        ext.launch_viterbi_v2_hi(Xt.contiguous(),T2,Wt,words,11); dcode=11
    elif variant=='V2-L16-2DLUT-KM':
        ext.launch_viterbi_v2_hi(Xt.contiguous(),T2,Wt,words,12); dcode=8
    else:
        ext.launch_viterbi_v4_L16(Xt.contiguous(),T4,Wt,words); dcode=21
    P=torch.empty((B,256),dtype=torch.float32,device=DEV)
    ext.launch_decode_tiles(words,emit_t,P,dcode)
    return P,words
@torch.no_grad()
def encode_tiles109(Xt,variant,Delta,weights=None):
    P,w=encode_points110((Xt/Delta).contiguous(),variant,weights)
    return P*Delta,w
@torch.no_grad()
def encode_cols109(Y,su2,variant,Delta):
    M=Y.shape[0]
    Xt=(Y/Delta).reshape(-1,256).contiguous()
    Wt=su2.reshape(-1,256).contiguous() if su2 is not None else None
    P,w=encode_points110(Xt,variant,Wt)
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
            Pv,_w=encode_cols109(t,su2,variant,Delta)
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
                Wt=su2.reshape(nt,256).repeat(Bpar,1).contiguous()
                P,_w=encode_points110(Xt,variant,Wt)
                Pc=(P*Delta).reshape(Bpar,nt,256).permute(1,2,0).reshape(M,Bpar)
                # exact per-row J delta; acceptance per 256-row tile (tile-summed) keeps every column tile a valid codeword
                dQ=Pc-V[:,s0:s1]
                Hsub=H_reg[s0:s1,s0:s1]
                dJ=((dQ@Hsub)*dQ).sum(-1)+2*(dQ*G[:,s0:s1]).sum(-1)
                dj_t=dJ.view(nt,256).sum(1)
                acc_t=(dj_t<0)
                dch=torch.where(acc_t.view(nt,1,1),dQ.view(nt,256,Bpar),torch.zeros((nt,256,Bpar),dtype=dQ.dtype,device=dQ.device)).view(M,Bpar)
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
    P,w=encode_points110(Xt,variant,Wt)
    return (P*Delta).reshape(B,nt,256).permute(1,0,2).reshape(M,B),w
@torch.no_grad()
def quantize_113_module(key,Hraw,variant='V2-L14-ICDF',bld=1,bpar=16,gammas=GAM_R0,sigma=1.0,mult=1.08,cap=0.328,p_bal=0.65,iter0_only=False,su_mode='default',return_su_modes=None):
    """exp113 Col256 V2-L14-ICDF quantizer; su_mode in default/ridge/blend05/var; optional return_su_modes list for post-BCD scaling study (solver/pack run once)."""
    from kernel106 import to_par
    t00=time.time()
    t_bal=time.time()
    C=codebook(); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    Whf=get_w(SRC,key).float(); M,N=Whf.shape
    Hc=bal_H(Hraw,p_bal)
    bal_s=time.time()-t_bal
    t_ctx=time.time()
    ctx=build_ctx85(Whf,Hc,Cf,blk=4096,sinkhorn=True,dc_mode='off',blk_out=128)
    ctx_s=time.time()-t_ctx
    Dc_use=ctx['Dc']; hs=hscale(ctx)
    su_eff=(ctx['su']*crms*PROD8*mult).half().float(); U=ctx['W_rot']/su_eff[:,None]
    beta0={'V2-L14-ICDF':1.0,'V2-L14-2DLUT-KM':0.75,'V2-L15-2DLUT-KM':0.70,'V2-L16-2DLUT-KM':0.70,'V4-L16-KMeans4D':0.85,'V4-L16-ICDF4':1.0}[variant]
    cols=torch.arange(0,N,32,device=DEV)
    sub=U[:,cols].reshape(-1,256)
    bestD=None
    for md_ in (0.55,0.7,0.85,1.0,1.15,1.3):
        Dc=beta0*md_
        P,_w=encode_tiles109(sub,variant,Dc)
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
    rlim=max(0.335,min(0.348,iter0_rms+0.005))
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
    # --- exp113 post-BCD su_eff scaling candidates (ridge-free true Hessian H_rot) ---
    Hrf=ctx['H_rot']
    Q=su_eff[:,None]*V2
    WH=ctx['W_rot']@Hrf
    exact_ratio=((WH*Q).sum(-1))/(((Q@Hrf)*Q).sum(-1)+1e-12)
    E_t=((WH)*ctx['W_rot']).sum(-1).clamp_min(0)
    E_q=((Q@Hrf)*Q).sum(-1).clamp_min(1e-30)
    var_ratio=torch.sqrt(E_t/E_q)
    su_ridge=(su_eff*exact_ratio).half().float()
    su_var=(su_eff*var_ratio).half().float()
    su_blend=(su_eff*((1.0-0.5)*exact_ratio+0.5*var_ratio)).half().float()
    su_cand={'default':su_final,'ridge':su_ridge,'blend05':su_blend,'var':su_var}
    if su_mode not in su_cand: raise ValueError(su_mode)
    su_final=su_cand[su_mode]
    su_fallback=False
    if su_mode!='default':
        _Wchk=decode_U85(V2,su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).to(torch.bfloat16).float().cpu()
        if rms_rel(_Wchk,Whf)>rlim:
            su_final=su_cand['default']; su_fallback=True
        del _Wchk
    refit=(su_mode!='default' and not su_fallback) or refit
    if return_su_modes is not None:
        for m in return_su_modes:
            if m not in su_cand: raise ValueError(m)
    t_pack=time.time()
    su2=(su_final.float()**2)
    nt=M//256
    Vrec=torch.empty_like(V2)
    Wwords=torch.zeros((nt,N,8),dtype=torch.int64,device=DEV)
    Bcol=max(1,min(64, int(2.5e8//max(nt*256*4,1))))  # keep tile buffer reasonable
    for c0 in range(0,N,Bcol):
        c1=min(N,c0+Bcol); bc=c1-c0
        Y=V2[:,c0:c1]
        Xt=(Y/Delta).permute(1,0).reshape(-1,256).contiguous()
        Wt=su2.reshape(nt,256).repeat(bc,1).contiguous()
        P,_w=encode_points110(Xt,variant,Wt)
        Vrec[:,c0:c1]=(P*Delta).reshape(bc,nt,256).permute(1,2,0).reshape(M,bc)
        Wwords[:,c0:c1,:]=_w.reshape(bc,nt,8).permute(1,0,2)
    biterr=float((Vrec.float()-V2.float()).abs().max())
    assert biterr==0.0, f'pack roundtrip bit_error {biterr} != 0.0'
    wn=Wwords.reshape(nt*N,8).cpu().numpy().astype(np.uint64)
    par=to_par(wn,nt,N)
    pack_s=round(time.time()-t_pack,1)
    W_unp=decode_U85(Vrec.float(),su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).to(torch.bfloat16)
    stats=dict(Delta_star=float(Delta),damp_star=damp_star,iter0_s=iter0_s,iter0_rms=round(iter0_rms,4),bcd_sec=bcd_sec,
               bit_error=biterr,refit_accept=bool(refit),rlim_used=rlim,
               rms=round(rms_rel(W_unp.float().cpu(),Whf),4),maxd=round(float((W_unp.float().cpu()-Whf).abs().max()),4),
               bal_s=round(bal_s,1),ctx_s=round(ctx_s,1),pack_s=pack_s,solve_s=round(time.time()-t00,1),
               rows=M,cols=N,packed_bytes=int(par.size*4),su_mode=su_mode,su_fallback=su_fallback,su_mode_effective=('default' if su_fallback else su_mode))
    out=dict(W=W_unp.cpu(),su=su_final.half().cpu(),sv=ctx['sv'].half().cpu(),
             packed_u4=torch.from_numpy(np.ascontiguousarray(par).copy()),stats=stats,Whf_cpu=Whf)
    if return_su_modes is not None:
        modes={}
        for m in return_su_modes:
            sm=su_cand[m]
            fb=False
            if m!='default':
                Wt_=decode_U85(V2,sm,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).to(torch.bfloat16)
                if rms_rel(Wt_.float().cpu(),Whf)>rlim:
                    sm=su_cand['default']; fb=True
            if m==su_mode and not fb and not su_fallback:
                Wm=W_unp.float().cpu()
            else:
                Wm=decode_U85(V2,sm,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).to(torch.bfloat16).float().cpu()
            modes[m]=dict(su=sm.half().cpu(),W=Wm,stats=dict(rms=round(rms_rel(Wm,Whf),4),
                maxd=round(float((Wm-Whf).abs().max()),4),sqnr_hraw=None,su_fallback=fb))
        out['su_modes']=modes
    del ctx,V0,V2,Vrec,W_unp,Wwords; gc.collect(); torch.cuda.empty_cache()
    return out
