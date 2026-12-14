"""exp103 trellis module quantizer: LDLQ-Viterbi InitB (bsub 16/256, 2-round) + tile re-Viterbi BCD."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from diag73 import get_w, sq_metrics, SRC, DEV
from packed85 import build_ctx85, decode_U85
from cslq import quantize as CQ
from fastcore.quantize import bal_H, hscale, rms_rel, PROD8, GAM_R0, codebook
from trellis103 import build_emit, viterbi_encode, decode_tiles
WORK=Path('../exp_opt103/work')
_EMITS={}
def get_emit(variant):
    if variant not in _EMITS:
        lut2d=None; lut4d=None
        if (WORK/'trellis_luts103.pt').exists():
            d=torch.load(str(WORK/'trellis_luts103.pt'),weights_only=False,map_location='cpu')
            lut2d=d.get('lut2d')
        if (WORK/'trellis_lut4d103.pt').exists():
            lut4d=torch.load(str(WORK/'trellis_lut4d103.pt'),weights_only=False,map_location='cpu')['lut4d']
        if variant=='V2-L16-2DLUT' and lut2d is None:
            from trellis103 import train_kmeans_nd
            torch.manual_seed(42)
            G2=torch.randn(2_000_000,2,device=DEV).abs()
            lut2d=train_kmeans_nd(G2,4096,seed=42,iters=40).half().cpu().numpy()
        if variant=='V4-L16-Sym4' and lut4d is None:
            from trellis103 import train_kmeans_nd
            torch.manual_seed(42)
            G4=torch.randn(2_000_000,4,device=DEV).abs()
            lut4d=train_kmeans_nd(G4,2048,seed=42,iters=40).half().cpu().numpy()
        emit,meta=build_emit(variant,lut2d,lut4d)
        _EMITS[variant]=(emit,meta)
    return _EMITS[variant]
@torch.no_grad()
def encode_tiles(X,variant,Delta,weights=None):
    """X [M,N] U-domain targets -> points [M,N] (Delta-scaled trellis points), words [M*ngtiles,8]."""
    emit,meta=get_emit(variant)
    M,N=X.shape; nt=N//256
    Xt=X.reshape(-1,256)
    words=viterbi_encode(Xt/Delta,emit,meta,weights=None if weights is None else (weights.repeat(Xt.shape[0]//weights.shape[0],1) if weights.dim()==2 and weights.shape[0]!=Xt.shape[0] else weights))
    P=decode_tiles(words,emit,meta,Xt.shape[0])*Delta
    return P.reshape(M,N),words
@torch.no_grad()
def ldlq_targets(U,H_it,bsub,variant,Delta,rounds=2):
    """Gauss-Seidel tile LDLQ: 256-col tiles right-to-left, exact future-tile compensation, joint Viterbi per tile."""
    M,N=U.shape
    L=CQ.block_ldl(H_it,bsub)
    V=torch.zeros_like(U)
    for t1 in range(N,0,-256):
        t0=t1-256
        text=U[:,t0:t1].clone()
        if t1<N:
            text=text+(U[:,t1:]-V[:,t1:])@L[t1:,t0:t1]
        Pv,_w=encode_tiles(text,variant,Delta)
        V[:,t0:t1]=Pv
    return V,V
@torch.no_grad()
def quantize_trellis_module(key,Hraw,variant,bsub_check=False,cap=0.328,mult=1.04):
    t00=time.time()
    emit,meta=get_emit(variant)
    C=codebook(); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    Whf=get_w(SRC,key).float(); M,N=Whf.shape
    Hc=bal_H(Hraw,0.65)
    ctx=build_ctx85(Whf,Hc,Cf,blk=4096,sinkhorn=True,dc_mode='off',blk_out=128)
    Dc_use=ctx['Dc']; hs=hscale(ctx)
    su_eff=(ctx['su']*crms*PROD8*mult).half().float(); U=ctx['W_rot']/su_eff[:,None]
    # Delta* sweep on subsample tiles (Euclidean)
    Xt=U.reshape(-1,256)
    sub=Xt[torch.randperm(Xt.shape[0],device=DEV)[:8192]]
    beta0={'V2-L14-ICDF':1.0402,'V4-L16-Sym4':0.8533,'V2-L16-ICDF':1.0402,'V1-L16':1.0402,'V2-L16-2DLUT':0.7}[variant]
    bestD=None
    for mult_d in (0.85,0.925,1.0,1.075,1.15):
        Dc=beta0*mult_d
        P,_=encode_tiles(sub,variant,Dc)
        mse=float(((sub-P)**2).mean())
        if bestD is None or mse<bestD[0]: bestD=(mse,Dc)
    Delta=bestD[1]
    # damp scan with InitB (bsub=256), first damp with iter0_rms<=cap
    damp_star=None; chosen=None; iter0_rms=None
    t_it=time.time()
    for damp in (0.05,0.10,0.15,0.20,0.28,0.38,0.50):
        H_it=ctx['H_rot']+damp*hs*ctx['M_rms']
        V0,T0=ldlq_targets(U,H_it,256,variant,Delta,rounds=2)
        Wd=decode_U85(V0,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
        r_=rms_rel(Wd,Whf); del Wd
        if damp_star is None and r_<=cap:
            damp_star=damp; chosen=(V0,); iter0_rms=r_; break
    if chosen is None:
        damp_star=0.50
        H_it=ctx['H_rot']+damp_star*hs*ctx['M_rms']
        V0,T0=ldlq_targets(U,H_it,256,variant,Delta,rounds=2)
        Wd=decode_U85(V0,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
        iter0_rms=rms_rel(Wd,Whf); del Wd; chosen=(V0,)
    V0=chosen[0]
    iter0_s=round(time.time()-t_it,1)
    W_iter0=decode_U85(V0,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).to(torch.bfloat16).cpu()
    iter0_extra={}
    if bsub_check:
        for bs_ in (16,):
            H_it=ctx['H_rot']+damp_star*hs*ctx['M_rms']
            Vb,Tb=ldlq_targets(U,H_it,bs_,variant,Delta,rounds=2)
            Wb=decode_U85(Vb,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).to(torch.bfloat16).cpu()
            iter0_extra[f'bsub{bs_}']=dict(rms=round(rms_rel(Wb,Whf),4))
            del Vb,Tb,Wb; gc.collect()
    # BCD tile re-Viterbi
    rlim=min(0.348,max(0.335,iter0_rms+0.005))
    gammas=list(GAM_R0)
    V=V0.clone()
    Wnorm=float(Whf.float().square().mean().sqrt()); WhfG=Whf.float().to(DEV)
    def rms_now(Vv):
        Wh=decode_U85(Vv,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128)
        r=float(((Wh-WhfG)**2).mean().sqrt()/Wnorm); del Wh; return r
    t_bcd=time.time()
    hist=[]
    for ps in range(4):
        prev_rms=rms_now(V)
        if ps==2 and prev_rms>rlim-0.01: gammas[2]=max(gammas[2],0.14)
        if ps==3 and prev_rms>rlim-0.004: gammas[3]=max(gammas[3],0.15)
        gamma=gammas[min(ps,3)]
        H_reg=ctx['H_rot']+gamma*hs*ctx['M_rms']
        Gm=(V-U)@H_reg
        Vprev=V.clone()
        for t0 in range(0,N,256):
            t1=t0+256
            diag=H_reg.diagonal()[t0:t1].clamp_min(1e-12)
            Y=V[:,t0:t1]-Gm[:,t0:t1]/diag.unsqueeze(0)
            Pc,words=encode_tiles(Y,variant,Delta,weights=diag.unsqueeze(0).repeat(M,1))
            dP=Pc-V[:,t0:t1]
            Htt=H_reg[t0:t1,t0:t1]
            dJ=((dP@Htt)*dP).sum(-1)+2*(dP*Gm[:,t0:t1]).sum(-1)
            acc=(dJ<0)
            dch=torch.where(acc.unsqueeze(-1),dP,torch.zeros_like(dP))
            V[:,t0:t1]=V[:,t0:t1]+dch
            Gm-=dch@H_reg[t0:t1,:]
        r_after=rms_now(V)
        hist.append(dict(pass_=ps,gamma=float(gamma),rms_after=round(r_after,4),prev_rms=round(prev_rms,4)))
        if r_after>max(rlim,prev_rms):
            V=Vprev; hist[-1]['reverted']=True; break
    bcd_sec=round(time.time()-t_bcd,1)
    V2=V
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
    Vrec,words=encode_tiles(V2,variant,Delta)
    biterr=float((Vrec.float()-V2.float()).abs().max())
    W_unp=decode_U85(Vrec.float(),su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).to(torch.bfloat16)
    W_bcd=decode_U85(V2,su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128)
    parity=float((W_unp.float().cpu()-W_bcd.cpu()).abs().max())
    stats=dict(Delta_star=float(Delta),damp_star=damp_star,iter0_s=iter0_s,iter0_rms=round(iter0_rms,4),bcd_sec=bcd_sec,
               bit_error=biterr,parity=parity,refit_accept=bool(refit),rlim_used=rlim,bsub_extra=iter0_extra,
               rms=round(rms_rel(W_unp.float().cpu(),Whf),4),maxd=round(float((W_unp.float().cpu()-Whf).abs().max()),4),
               solve_s=round(time.time()-t00,1))
    out=dict(W=W_unp.cpu(),W_iter0=W_iter0,words=words.cpu(),su=su_final.half().cpu(),sv=ctx['sv'].half().cpu(),stats=stats,Whf_cpu=Whf)
    del ctx,V0,V2,Vrec,W_unp,W_bcd; gc.collect(); torch.cuda.empty_cache()
    return out
