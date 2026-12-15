"""exp104 Col256 trellis quantizer: HIP-Viterbi encode, GS 1-col LDLQ InitB, blocked 1-col BCD."""
import sys,os,json,math,time,gc,torch,statistics
sys.path[:0]=['../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from torch.utils.cpp_extension import load as _tload
from diag73 import get_w, sq_metrics, SRC, DEV
from packed85 import build_ctx85, decode_U85
from cslq import quantize as CQ
from fastcore.quantize import bal_H, hscale, rms_rel, PROD8, GAM_R0, codebook
from trellis103 import build_emit, decode_tiles
WORK=Path('../exp_opt104/work')
_EXT=None
def ENC():
    global _EXT
    if _EXT is None:
        import shutil
        bd=str(WORK/'extbuildenc')
        _EXT=_tload(name='enc104ext',sources=[str(Path('scripts/enc104.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=bd,verbose=False)
    return _EXT
_EMITS={}
def get_emit104(variant):
    if variant not in _EMITS:
        if variant=='V2-L12-ICDF':
            nd=statistics.NormalDist()
            mag=np.array([nd.inv_cdf(0.5+(j+0.5)/256.0) for j in range(128)],dtype=np.float32).astype(np.float16).astype(np.float32)
            W=np.arange(4096,dtype=np.int64)
            h=(W*0x2C1B3C6D)&0xFFFFFFFF; h=h^(h>>16)
            b0=(h>>24).astype(np.int64); b1=((h>>16)&255).astype(np.int64)
            w0=np.where((b0>>7)&1,-1.0,1.0).astype(np.float32)*mag[b0&127]
            w1=np.where((b1>>7)&1,-1.0,1.0).astype(np.float32)*mag[b1&127]
            emit=np.stack([w0,w1],axis=1).astype(np.float32); meta=dict(L=8,k=4,V=2,Wbits=12)
        elif variant=='V4-L16-Sym4':
            lut4d=torch.load('../exp_opt103/work/trellis_lut4d103.pt',weights_only=False,map_location='cpu')['lut4d']
            emit,meta=build_emit(variant,None,lut4d)
        else:
            emit,meta=build_emit(variant,None,None)
        _EMITS[variant]=(emit,meta)
    return _EMITS[variant]
VARMAP={'V2-L14-ICDF':4,'V2-L12-ICDF':5,'V4-L16-Sym4':6}
@torch.no_grad()
def encode_col(ycol,su2,variant,Delta):
    """ycol [M] targets (one column) -> points [M], words [ntiles,8]. Weighted by su2 if given."""
    emit,meta=get_emit104(variant)
    ext=ENC()
    M=ycol.shape[0]; nt=M//256
    Xt=(ycol/Delta).reshape(nt,256).contiguous()
    emit_t=torch.from_numpy(np.ascontiguousarray(emit)).to(DEV)
    words=torch.empty((nt,8),dtype=torch.int64,device=DEV)
    if su2 is not None:
        Wt=su2.reshape(nt,256).contiguous()
    else:
        Wt=torch.empty(0,dtype=torch.float32,device=DEV)
    ext.launch_viterbi(Xt,emit_t,Wt,words,VARMAP[variant])
    P=decode_tiles(words,emit,meta,nt)*Delta
    return P.reshape(M),words
@torch.no_grad()
def iter0_col256(U,H_it,variant,Delta,su_row,bsub=64):
    """Exact 1-col LDLQ (blocked B=64 factor, GS right-to-left). Returns V, words [nt_total,8] per col stored list."""
    M,N=U.shape
    L=CQ.block_ldl(H_it,bsub)
    su2=(su_row.float()**2)
    V=torch.zeros_like(U)
    words_all=torch.empty((N,M//256,8),dtype=torch.int64,device=DEV)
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
            Pv,w=encode_col(t,su2,variant,Delta)
            V[:,i]=Pv; words_all[i]=w
    return V,words_all
@torch.no_grad()
def bcd_col256(U_star,H_rot,M_rms,h_scale,V0,su_eff,ctx,W_hf,variant,Delta,gammas=GAM_R0,P=4,rms_limit=0.335,proactive=True):
    t00=time.time()
    M,N=U_star.shape
    su2=(su_eff.float()**2)
    Wnorm=float(W_hf.float().square().mean().sqrt()); WhfG=W_hf.float().to(DEV)
    def rms_now(Vv):
        Wh=decode_U85(Vv,su_eff,ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],4096,128)
        r=float(((Wh-WhfG)**2).mean().sqrt()/Wnorm); del Wh; return r
    V=V0.clone(); hist=[]
    gam=list(gammas)
    for ps in range(P):
        prev_rms=rms_now(V)
        if proactive and P>=4:
            if ps==2 and prev_rms>rms_limit-0.01: gam[2]=max(gam[2],0.14)
            if ps==3 and prev_rms>rms_limit-0.004: gam[3]=max(gam[3],0.15)
        gamma=gam[min(ps,3)]
        H_reg=H_rot+gamma*h_scale*M_rms
        G=(V-U_star)@H_reg
        Vprev=V.clone()
        for b1 in range(N,0,-64):
            b0=max(0,b1-64)
            dQblk=torch.zeros_like(V[:,b0:b1])
            for j in range(b1-1,b0-1,-1):
                hjj=float(H_reg[j,j])
                if hjj<1e-12: continue
                y=V[:,j]-G[:,j]/hjj
                Pc_old=V[:,j].clone()
                Pc,_w=encode_col(y,su2,variant,Delta)
                dq=Pc-Pc_old
                # per-tile delta (ticket formula with su^2)
                dqt=dq.reshape(-1,256); gt=G[:,j].reshape(-1,256); st=su2.reshape(-1,256)
                dtile=(st*(hjj*dqt*dqt+2*dqt*gt)).sum(1)
                acc_tile=dtile<0
                mask=acc_tile.repeat_interleave(256)
                dch=torch.where(mask,dq,torch.zeros_like(dq))
                V[:,j]=Pc_old+dch
                dQblk[:,j-b0]=dch
                G-=dch.unsqueeze(1)*H_reg[j:j+1,:]
            # (G already updated rank-1 per column above; block flush is identity here)
        r_after=rms_now(V)
        hist.append(dict(pass_=ps,gamma=float(gamma),rms_after=round(r_after,4),prev_rms=round(prev_rms,4)))
        if r_after>max(rms_limit,prev_rms):
            V=Vprev; hist[-1]['reverted']=True; break
    return V,hist,round(time.time()-t00,1)
@torch.no_grad()
def quantize_col256_module(key,Hraw,variant,cap=0.328,mult=1.04):
    t00=time.time()
    get_emit104(variant)
    C=codebook(); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    Whf=get_w(SRC,key).float(); M,N=Whf.shape
    Hc=bal_H(Hraw,0.65)
    ctx=build_ctx85(Whf,Hc,Cf,blk=4096,sinkhorn=True,dc_mode='off',blk_out=128)
    Dc_use=ctx['Dc']; hs=hscale(ctx)
    su_eff=(ctx['su']*crms*PROD8*mult).half().float(); U=ctx['W_rot']/su_eff[:,None]
    beta0={'V2-L14-ICDF':1.0402,'V2-L12-ICDF':1.0,'V4-L16-Sym4':0.8533}[variant]
    # Delta sweep on subsample columns (Euclidean)
    cols=torch.arange(0,N,16,device=DEV)
    sub=U[:,cols].reshape(-1,256)
    su2full=(su_eff.float()**2)
    bestD=None
    for md_ in (0.85,0.925,1.0,1.075,1.15,1.3):
        Dc=beta0*md_
        P,_w=encode_col(sub.reshape(-1),su2full.repeat_interleave(256) if False else None,variant,Dc) if False else (None,None)
        # encode subsample tiles directly
        emit,meta=get_emit104(variant)
        ext=ENC()
        Xt=(sub/Dc).reshape(-1,256).contiguous()
        words=torch.empty((Xt.shape[0],8),dtype=torch.int64,device=DEV)
        emit_t=torch.from_numpy(np.ascontiguousarray(emit)).to(DEV)
        ext.launch_viterbi(Xt,emit_t,torch.empty(0,dtype=torch.float32,device=DEV),words,VARMAP[variant])
        P=decode_tiles(words,emit,meta,Xt.shape[0])*Dc
        mse=float(((sub.reshape(-1,256)-P)**2).mean())
        if bestD is None or mse<bestD[0]: bestD=(mse,Dc)
    Delta=bestD[1]
    damp_star=None; chosen=None; iter0_rms=None
    t_it=time.time()
    for damp in (0.05,0.10,0.15,0.20,0.28,0.38,0.50):
        H_it=ctx['H_rot']+damp*hs*ctx['M_rms']
        V0,w0=iter0_col256(U,H_it,variant,Delta,su_eff)
        Wd=decode_U85(V0,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
        r_=rms_rel(Wd,Whf); del Wd
        if damp_star is None and r_<=cap:
            damp_star=damp; chosen=(V0,w0); iter0_rms=r_; break
    if chosen is None:
        damp_star=0.50
        H_it=ctx['H_rot']+damp_star*hs*ctx['M_rms']
        V0,w0=iter0_col256(U,H_it,variant,Delta,su_eff)
        Wd=decode_U85(V0,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).cpu()
        iter0_rms=rms_rel(Wd,Whf); del Wd; chosen=(V0,w0)
    V0,w0=chosen
    iter0_s=round(time.time()-t_it,1)
    W_iter0=decode_U85(V0,su_eff,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).to(torch.bfloat16).cpu()
    rlim=min(0.348,max(0.335,iter0_rms+0.005))
    V2,hist,bcd_sec=bcd_col256(U,ctx['H_rot'],ctx['M_rms'],hs,V0,su_eff,ctx,Whf,variant,Delta,gammas=GAM_R0,P=4,rms_limit=rlim,proactive=True)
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
    # pack verify: re-encode columns of V2 (weighted), decode, compare
    Vrec=torch.empty_like(V2); words_all=torch.empty((N,M//256,8),dtype=torch.int64,device=DEV)
    su2=(su_final.float()**2) if False else (su_eff.float()**2)
    for j in range(N):
        Pv,w=encode_col(V2[:,j],su2,variant,Delta)
        Vrec[:,j]=Pv; words_all[j]=w
    biterr=float((Vrec.float()-V2.float()).abs().max())
    W_unp=decode_U85(Vrec.float(),su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128).to(torch.bfloat16)
    W_bcd=decode_U85(V2,su_final,ctx['sv'],Dc_use,ctx['din'],ctx['dout'],4096,128)
    parity=float((W_unp.float().cpu()-W_bcd.cpu()).abs().max())
    stats=dict(Delta_star=float(Delta),damp_star=damp_star,iter0_s=iter0_s,iter0_rms=round(iter0_rms,4),bcd_sec=bcd_sec,
               bit_error=biterr,parity=parity,refit_accept=bool(refit),rlim_used=rlim,
               rms=round(rms_rel(W_unp.float().cpu(),Whf),4),maxd=round(float((W_unp.float().cpu()-Whf).abs().max()),4),
               solve_s=round(time.time()-t00,1))
    out=dict(W=W_unp.cpu(),W_iter0=W_iter0,words=words_all.cpu(),su=su_final.half().cpu(),sv=ctx['sv'].half().cpu(),stats=stats,Whf_cpu=Whf)
    del ctx,V0,V2,Vrec,W_unp,W_bcd; gc.collect(); torch.cuda.empty_cache()
    return out
