"""exp75: unit-scale rotated-space packed quantizer.
HF layout [M=out,N=in]. Decode: W = dout * Had0(su * C[idx]) * Had1(.) * (din/Dc)
  i.e. W_hat = diag(dout) Had_out^T diag(su) C[idx] Had_in diag(din/Dc), Had block128 orthonormal.
iter0: block-16 LDLQ along N on U_star=W_rot/su with H_rot + damp_rel*mean(diagH)*M_rms, unit-scale NN.
BCD: fastbcd71 structure with s=1.0 exactly (no per-block scale), raw cstar IVF probe, exact dJ guard.
Packed payload: idx uint16 [M,N//8] + su fp16 [M] + Dc fp16 [N] + seed42 signs (regenerated) + shared C."""
import sys,os,json,math,time,torch
sys.path[:0]=['../exp_opt75/scripts','../exp_opt71/scripts','../exp_opt74/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8, incoh as I
from cslq import quantize as CQ
DEV='cuda:0'
HB=CQ.hadamard(128).to(DEV)

def signs(n):
    return I.signs(n,seed=42)  # CUDA float +-1, seed42 (same generator as incoh)

@torch.no_grad()
def to_rot(W,Dc,din,dout):
    """W_rot = R_out^T @ W @ T_in^{-1}; R_out^T=Had_out diag(dout); T_in^{-1}=diag(Dc/din) Had_in^T."""
    y=W.float().to(DEV)*(Dc.float().to(DEV)/din)[None,:]*dout[:,None]
    y=CQ.preapply_had(y,1); y=CQ.preapply_had(y,0)
    return y.contiguous()

@torch.no_grad()
def decode_U(U,su,Dc,din,dout):
    """U [M,N] (fp32) -> W_hat HF [M,N]."""
    y=U*su.float().to(DEV)[:,None]
    y=CQ.preapply_had(y,0); y=y*dout[:,None]
    y=CQ.preapply_had(y,1); y=y*(din/Dc.float().to(DEV))[None,:]
    return y.contiguous()

@torch.no_grad()
def decode_idx(idx,Cf,su,Dc,din,dout):
    M,nb=idx.shape; n=nb*8
    U=Cf[idx.to(DEV).long().reshape(-1)].reshape(M,n)
    return decode_U(U,su,Dc,din,dout)

@torch.no_grad()
def rot_hessian(H,Dc,din):
    """H_rot = T_in H T_in^T, T_in=Had_in diag(din/Dc)."""
    X=H.float().to(DEV)*(din/Dc.float().to(DEV))[None,:]
    X=CQ.preapply_had(X,1)
    X=X*(din/Dc.float().to(DEV))[:,None]
    X=CQ.preapply_had(X,0)
    return X.contiguous()

@torch.no_grad()
def mrms_matrix(Dc):
    """M_rms = Had_in diag(1/Dc^2) Had_in^T (block-diag 128)."""
    N=Dc.shape[0]; Dc=Dc.float().to(DEV)
    M=torch.zeros(N,N,device=DEV)
    for b0 in range(0,N,128):
        w=1.0/Dc[b0:b0+128].square()
        M[b0:b0+128,b0:b0+128]=HB@(w[:,None]*HB)
    return M

@torch.no_grad()
def iter0_ldlq(U_star,H_reg,C,srch):
    """Block-16 LDLQ along axis1 (N), vectorized over rows M. Returns idx [M,N//8] int64 GPU, Q [M,N]."""
    M,N=U_star.shape
    L=None
    base=float(H_reg.diagonal().mean())
    eye=torch.eye(N,device=DEV)
    for esc in (0.0,1e-6,1e-4,1e-2):
        try: L=CQ.block_ldl(H_reg+eye*(esc*base),16); break
        except Exception: pass
    if L is None: raise RuntimeError('ldl failed')
    Q=torch.zeros_like(U_star); idx=torch.zeros((M,N//8),dtype=torch.int64,device=DEV)
    for i0 in range(N//16-1,-1,-1):
        sl=slice(i0*16,(i0+1)*16)
        rows=U_star[:,sl].clone()
        if i0+1<N//16:
            err=U_star[:,(i0+1)*16:]-Q[:,(i0+1)*16:]
            rows=rows+err@L[(i0+1)*16:,i0*16:(i0+1)*16]
        ii=S8.nearest8(rows.reshape(-1,8),C,srch).reshape(M,2)
        idx[:,i0*2:(i0+1)*2]=ii
        Q[:,sl]=C[ii.reshape(-1)].float().reshape(M,16)
    return idx,Q

@torch.no_grad()
def bcd_v75(U_star,W_rot,H_rot,M_rms,diagH_mean,C,ivf,idx0,su,Dc,din,dout,W_hf,
            gammas=(0.40,0.20,0.10,0.05),P=4,refit_passes=(),rms_limit=0.335,K=32,S=32):
    """Unit-scale (s=1) GH-BCD on (U_star, U_hat=C[idx], H_reg_rot). Returns idx, su, history, sec."""
    t00=time.time()
    M,N=U_star.shape; nb=N//8
    Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    cent,hn2,Cidx,Cvecs,Nbr=ivf['cent'],ivf['half_norm2'],ivf['Cidx'],ivf['Cvecs'],ivf['Nbr']
    idx_cur=idx0.to(DEV).long().clone()
    U_hat=Cf[idx_cur.reshape(-1)].reshape(M,N).clone()
    U_star=U_star.clone(); W_rot=W_rot.clone()
    su=su.float().to(DEV).clone()
    Wnorm=float(W_hf.float().square().mean().sqrt())
    def rms_now(Uh,su_):
        Wh=decode_U(Uh,su_,Dc,din,dout)
        r=float(((Wh-W_hf.float().to(DEV))**2).mean().sqrt()/Wnorm); del Wh; return r
    hist=[]; trig={'revert':0}
    gam=list(gammas)
    for ps in range(P):
        lam=gam[min(ps,len(gam)-1)]*diagH_mean
        H_reg=H_rot+lam*M_rms
        invs=torch.linalg.inv(torch.stack([H_reg[b:b+8,b:b+8] for b in range(0,N,8)]))
        G=(U_star-U_hat)@H_reg
        J_start=float(-((U_hat-U_star)*G).sum())
        idx_start=idx_cur.clone(); Uh_start=U_hat.clone()
        rms_start=rms_now(U_hat,su)
        local=(ps==P-1); nprobe=3
        acc_tot=0
        for sb in range(0,nb,S):
            se=min(sb+S,nb); c0,c1=sb*8,se*8
            Gtile=G[:,c0:c1].clone(); Dtile=torch.zeros_like(Gtile); Htile=H_reg[c0:c1,c0:c1]
            for jj in range(se-sb):
                bi=sb+jj; b=bi*8
                Eb=U_hat[:,b:b+8]; Gb=Gtile[:,jj*8:jj*8+8]
                cstar=Eb+Gb@invs[bi]
                Hbb=H_reg[b:b+8,b:b+8]
                qall=((Cf@Hbb)*Cf).sum(-1)
                a_vec=Eb@Hbb+Gb
                dch=torch.zeros_like(Eb); newidx=idx_cur[:,bi].clone()
                if local:
                    cand_idx=Nbr[idx_cur[:,bi]][:,:K]; cand_vecs=Cf[cand_idx]
                else:
                    sc=torch.mm(cstar.half(),cent.T)-hn2[None,:]
                    u=sc.topk(nprobe,dim=1).indices
                    cand_idx=Cidx[u].reshape(M,-1); cand_vecs=Cvecs[u].reshape(M,-1,8).float()
                dot=torch.bmm(cand_vecs,a_vec.unsqueeze(-1)).squeeze(-1)
                scores=qall[cand_idx]-2.0*dot
                kb=scores.argmin(1); best_idx=cand_idx.gather(1,kb.view(-1,1)).squeeze(1)
                dc=Cf[best_idx]-Eb
                dJ=-2.0*(dc*Gb).sum(-1)+((dc@Hbb)*dc).sum(-1)
                acc=dJ<0; acc_tot+=int(acc.sum())
                dch=torch.where(acc.view(-1,1),dc,torch.zeros_like(dc))
                newidx=torch.where(acc,best_idx,newidx)
                U_hat[:,b:b+8]=U_hat[:,b:b+8]+dch; Dtile[:,jj*8:jj*8+8]=dch; idx_cur[:,bi]=newidx
                if jj<se-sb-1:
                    Gtile[:,(jj+1)*8:]-=dch@Htile[jj*8:jj*8+8,(jj+1)*8:]
            G-=Dtile@H_reg[c0:c1,:]
        J_end=float(-((U_hat-U_star)*G).sum())
        rms_new=rms_now(U_hat,su)
        mono_ok=J_end<=J_start+1e-9*max(1.0,abs(J_start))
        rec=dict(pass_=ps,gamma=gam[min(ps,len(gam)-1)],J_start=J_start,J_end=J_end,mono_ok=bool(mono_ok),
                 acc_frac=acc_tot/(M*nb),rms_after=rms_new)
        if (rms_new>rms_limit and (ps>0 or rms_new>=rms_start)) or not mono_ok:
            trig['revert']+=1; idx_cur.copy_(idx_start); U_hat.copy_(Uh_start)
            gam=[min(g*1.5,3.0) for g in gam]; rec['reverted']=True; hist.append(rec); continue
        rec['reverted']=False; hist.append(rec)
        if ps in refit_passes:
            num=((W_rot@H_reg)*U_hat).sum(-1); den=((U_hat@H_reg)*U_hat).sum(-1)+1e-12
            su_new=(num/den).half().float()
            su=su_new; U_star=W_rot/su[:,None]
            hist[-1]['su_refit']=True
    return idx_cur.cpu(),su.cpu(),hist,trig,round(time.time()-t00,2)
