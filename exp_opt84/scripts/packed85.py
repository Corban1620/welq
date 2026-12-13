"""exp76: strict <=2.011bpw packable quantizer, generalized from exp75.
Decode: W = dout * Had_out(su*C[idx]) * sv * Had_in(.) * (din/Dc)   [Had_out block128]
T_in = diag(sv) Had_in diag(din/Dc); H_rot=T_in H T_in^T; M_rms=T_in T_in^T.
All of su/sv fp16-quantized BEFORE solver use; Dc solver fp32 (packed fp16 -> parity from Dc rounding).
BCD: unit-scale GH-BCD (s=1) with FIXED RMS checkpoint: accept pass if rms<=max(limit,prev_rms);
revert only if rms>limit AND rms>prev_rms, then single local fallback pass at higher gamma."""
import sys,os,json,math,time,torch
sys.path[:0]=['../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt71/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8, incoh as I
from packed75 import iter0_ldlq, signs
from cslq import quantize as CQ
DEV='cuda:0'
H64=CQ.hadamard(64).to(DEV)
_H4096=None
def had4096():
    global _H4096
    if _H4096 is None: _H4096=CQ.hadamard(4096).to(DEV)
    return _H4096

@torch.no_grad()
def had_in_apply(x,dim,blk):
    if blk==128: return CQ.preapply_had(x,dim,128)
    assert blk==4096
    if dim==0: return had_in_apply(x.T.contiguous(),1,blk).T.contiguous()
    shp=x.shape; R=shp[0]; C=shp[1]
    xr=x.reshape(R,C//4096,64,64)
    y=torch.matmul(H64,xr); y=torch.matmul(y,H64)
    return y.reshape(shp)

@torch.no_grad()
def to_rot85(W,Dc,sv,din,dout,blk,blk_out=128):
    y=W.float().to(DEV)*(Dc.float().to(DEV)/din)[None,:]*dout[:,None]
    y=had_in_apply(y,1,blk); y=y/sv.float().to(DEV)[None,:]
    y=(CQ.preapply_had(y,0,blk_out) if blk_out>0 else y)
    return y.contiguous()

@torch.no_grad()
def decode_U85(U,su,sv,Dc,din,dout,blk,blk_out=128):
    y=U*su.float().to(DEV)[:,None]
    y=(CQ.preapply_had(y,0,blk_out) if blk_out>0 else y); y=y*dout[:,None]*sv.float().to(DEV)[None,:]
    y=had_in_apply(y,1,blk); y=y*(din/Dc.float().to(DEV))[None,:]
    return y.contiguous()

@torch.no_grad()
def decode_idx85(idx,Cf,su,sv,Dc,din,dout,blk,blk_out=128):
    M,nb=idx.shape; n=nb*8
    U=Cf[idx.to(DEV).long().reshape(-1)].reshape(M,n)
    return decode_U85(U,su,sv,Dc,din,dout,blk,blk_out)

@torch.no_grad()
def rot_hessian76(H,Dc,sv,din,blk):
    Dc=Dc.float().to(DEV); sv=sv.float().to(DEV); din=din.float().to(DEV)
    X=H.float().to(DEV)*(din/Dc)[None,:]
    X=had_in_apply(X,1,blk); X=X*sv[None,:]
    X=X*(din/Dc)[:,None]
    X=had_in_apply(X,0,blk)
    X=X*sv[:,None]
    return X.contiguous()

@torch.no_grad()
def mrms76(Dc,sv,blk):
    N=Dc.shape[0]; Dc=Dc.float().to(DEV); sv=sv.float().to(DEV)
    M=torch.zeros(N,N,device=DEV)
    Hb=CQ.hadamard(blk).to(DEV) if blk==128 else had4096()
    for b0 in range(0,N,blk):
        w=1.0/Dc[b0:b0+blk].square()
        Mb=Hb@(w[:,None]*Hb)
        Mb=sv[b0:b0+blk][:,None]*Mb*sv[b0:b0+blk][None,:]
        M[b0:b0+blk,b0:b0+blk]=Mb
    return M

def build_ctx85(Whf,Hc,Cf,blk=128,sinkhorn=False,dc_mode='off',blk_out=128):
    """dc_mode: 'off' | ('a25',15.0) | ('a15',8.0). Returns ctx with fp16-quantized su/sv (as float), Dc fp32."""
    t0=time.time()
    M,N=Whf.shape; din=signs(N); dout=signs(M)
    if dc_mode=='off':
        Dc=torch.ones(N,device=DEV)
    else:
        alpha={'a25':0.25,'a15':0.15,'a08':0.08,'a12':0.12}.get(dc_mode[0],0.15); cap=float(dc_mode[1])
        Hf=Hc.float().to(DEV); diag=Hf.diagonal().clamp_min(0); med=diag.median().clamp_min(1e-12)
        Dc=((diag/med).clamp_min(1.0)**alpha).clamp(max=cap)
    W_rot0=to_rot85(Whf,Dc,torch.ones(N,device=DEV),din,dout,blk,blk_out)
    crms=float(Cf.square().mean().sqrt())
    su=(W_rot0.square().mean(1).sqrt()/crms).clamp_min(1e-6).half().float()
    if sinkhorn:
        su0=su.clone()
        U1=W_rot0/su0[:,None]
        sv=(U1.square().mean(0).sqrt()/crms).clamp_min(1e-4).half().float()
        U2=U1/sv[None,:]
        su2=(U2.square().mean(1).sqrt()/crms).clamp_min(1e-6)
        su=(su0*su2).half().float()
    else:
        sv=torch.ones(N,device=DEV)
    W_rot=W_rot0/sv[None,:]
    U_star=W_rot/su[:,None]
    H_rot=rot_hessian76(Hc,Dc,sv,din,blk)
    M_rms=mrms76(Dc,sv,blk)
    dmean=float(Hc.float().diagonal().mean())
    return dict(Dc=Dc,sv=sv,su=su,din=din,dout=dout,W_rot=W_rot,U_star=U_star.contiguous(),blk_out=blk_out,
                H_rot=H_rot,M_rms=M_rms,dmean=dmean,blk=blk,build_sec=round(time.time()-t0,2))

@torch.no_grad()
def bcd_v76(U_star,W_rot,H_rot,M_rms,dmean,C,ivf,idx0,su,sv,Dc,din,dout,W_hf,blk,
            gammas=(0.25,0.12,0.06,0.03),P=4,nprobes=(3,3,3),rms_limit=0.335,K=32,S=32):
    """Unit-scale GH-BCD with fixed RMS checkpoint + single local fallback on revert."""
    t00=time.time()
    M,N=U_star.shape; nb=N//8
    Cf=C.float()
    cent,hn2,Cidx,Cvecs,Nbr=ivf['cent'],ivf['half_norm2'],ivf['Cidx'],ivf['Cvecs'],ivf['Nbr']
    idx_cur=idx0.to(DEV).long().clone()
    U_hat=Cf[idx_cur.reshape(-1)].reshape(M,N).clone()
    Wnorm=float(W_hf.float().square().mean().sqrt()); W_hfG=W_hf.float().to(DEV)
    def rms_now(Uh):
        Wh=decode_U76(Uh,su,sv,Dc,din,dout,blk)
        r=float(((Wh-W_hfG)**2).mean().sqrt()/Wnorm); del Wh; return r
    def run_pass(gamma,local,nprobe,idx_in,Uh_in):
        H_reg=H_rot+gamma*dmean*M_rms
        invs=torch.linalg.inv(torch.stack([H_reg[b:b+8,b:b+8] for b in range(0,N,8)]))
        G=(U_star-Uh_in)@H_reg
        J0=float(-((Uh_in-U_star)*G).sum())
        idx=idx_in.clone(); Uh=Uh_in.clone(); acc_tot=0
        for sb in range(0,nb,S):
            se=min(sb+S,nb); c0,c1=sb*8,se*8
            Gtile=G[:,c0:c1].clone(); Dtile=torch.zeros_like(Gtile); Htile=H_reg[c0:c1,c0:c1]
            for jj in range(se-sb):
                bi=sb+jj; b=bi*8
                Eb=Uh[:,b:b+8]; Gb=Gtile[:,jj*8:jj*8+8]
                cstar=Eb+Gb@invs[bi]
                Hbb=H_reg[b:b+8,b:b+8]
                qall=((Cf@Hbb)*Cf).sum(-1)
                a_vec=Eb@Hbb+Gb
                if local:
                    cand_idx=Nbr[idx[:,bi]][:,:K]; cand_vecs=Cf[cand_idx]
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
                Uh[:,b:b+8]=Uh[:,b:b+8]+dch; Dtile[:,jj*8:jj*8+8]=dch
                idx[:,bi]=torch.where(acc,best_idx,idx[:,bi])
                if jj<se-sb-1:
                    Gtile[:,(jj+1)*8:]-=dch@Htile[jj*8:jj*8+8,(jj+1)*8:]
            G-=Dtile@H_reg[c0:c1,:]
        J1=float(-((Uh-U_star)*G).sum())
        return idx,Uh,dict(J_start=J0,J_end=J1,mono_ok=bool(J1<=J0+1e-9*max(1.0,abs(J0))),
                           acc_frac=acc_tot/(M*nb),rms_after=rms_now(Uh),gamma=gamma,local=bool(local))
    hist=[]; trig={'revert':0,'fallback':0}
    gam=list(gammas)
    for ps in range(P):
        prev_rms=rms_now(U_hat)
        local=(ps==P-1); nprobe=nprobes[min(ps,len(nprobes)-1)]
        idx_new,Uh_new,rec=run_pass(gam[min(ps,len(gam)-1)],local,nprobe,idx_cur,U_hat)
        accept=(rec['rms_after']<=max(rms_limit,prev_rms)) and rec['mono_ok']
        rec['pass_']=ps; rec['prev_rms']=prev_rms; rec['accepted']=bool(accept)
        hist.append(rec)
        if accept:
            idx_cur,U_hat=idx_new,Uh_new; continue
        trig['revert']+=1; rec['reverted']=True
        # single local fallback pass at higher gamma from checkpoint
        trig['fallback']+=1
        idx_f,Uh_f,recf=run_pass(gam[min(ps,len(gam)-1)]*1.5,True,K,idx_cur,U_hat)
        recf['pass_']=ps; recf['fallback']=True; recf['prev_rms']=prev_rms
        recf['accepted']=bool((recf['rms_after']<=max(rms_limit,prev_rms)) and recf['mono_ok'])
        hist.append(recf)
        if recf['accepted']: idx_cur,U_hat=idx_f,Uh_f
        break
    return idx_cur.cpu(),hist,trig,round(time.time()-t00,2)
