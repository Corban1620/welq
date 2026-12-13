"""exp74: strictly-packable native WELQ packed quantizer.
iter0 = exp72/73 pipeline (Dc cap15 alpha .25 + incoh LDLQ + refit) with damping base floor -> 0,
capturing packed components (idx, su2, sv2, Dc, din, dout). BCD = bcd_v74_packed: updates ONLY
idx (encoded-domain blocks), scales frozen (or 1D refit between passes), zero per-block scales.
Decode (engine [k=in, n=out]): y=Had0(C[idx]); y*=su2[:,None]; y*=din[:,None]; y=Had1(y);
y*=sv2[None,:]; y*=dout[None,:]; y/=Dc[:,None].  Had*_ = preapply_had block128 orthonormal."""
import sys,os,json,math,time,torch
sys.path[:0]=['../exp_opt74/scripts','../exp_opt71/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8, incoh as I, diag60 as D60
from cslq import quantize as CQ
from welq4_engine import refit_gpu
DEV='cuda:0'
HB=CQ.hadamard(128).to(DEV)  # orthonormal Sylvester, symmetric involution

@torch.no_grad()
def incoh_components(Wt,H,C,base_floor=0.0):
    """diag60.quantize_incoh_mode replicated with idx capture + base_floor param."""
    Wf=Wt.float().to(DEV); Hf=H.float().to(DEV); Hf=(Hf+Hf.T)/2
    x,su,sv,din,dout=I.regularize_sign(Wf)
    Hs=CQ.rotate_hessian(Hf,su)
    A=CQ.preapply_had(Hs,0); A=A*din[:,None]; A=CQ.preapply_had(A,0)
    A=CQ.preapply_had(A,1); A=A*din[None,:]; A=CQ.preapply_had(A,1)
    Hs=(A+A.T)/2
    diagmean=float(Hs.diag().mean()); base=max(diagmean,base_floor)
    eye=torch.eye(Hs.shape[0],device=DEV); L=None; used=None
    for mult in (0.025,0.1,0.5,2.0):
        try: L=CQ.block_ldl(Hs+eye*(mult*base),16); used=mult; break
        except Exception: pass
    if L is None: raise RuntimeError('ldl ladder failed')
    srch=S8.make_search(C); kk,nn=x.shape
    idx=torch.zeros((kk,nn//8),dtype=torch.int64,device=DEV); q=torch.zeros_like(x)
    for i0 in range(kk//16-1,-1,-1):
        rows=x[i0*16:(i0+1)*16]
        if i0+1<kk//16:
            err=x[(i0+1)*16:]-q[(i0+1)*16:]
            rows=rows+L[(i0+1)*16:,i0*16:(i0+1)*16].T@err
        ii=S8.nearest8(rows.reshape(-1,8),C,srch).reshape(16,nn//8)
        idx[i0*16:(i0+1)*16]=ii
        q[i0*16:(i0+1)*16]=C[ii.reshape(-1)].float().reshape(16,nn)
    y=CQ.preapply_had(q,0); y=y*su; y=y*din[:,None]
    y=CQ.preapply_had(y,1); y=y*sv.to(DEV); y=y*dout[None,:]
    Hd=Hf+eye*0.025*Hf.diag().mean()
    y,su2,sv2=refit_gpu(Wf,y,Hd,su.view(kk,1),sv.view(1,nn).to(DEV),damping=0.025)
    comp=dict(idx=idx.cpu(),su2=su2.view(-1).cpu(),sv2=sv2.view(-1).cpu(),
              din=din.cpu(),dout=dout.cpu(),mult_used=used,diagmean_Hs=diagmean,base_used=base)
    return y.cpu(),comp

@torch.no_grad()
def iter0_packed(Wt,H,C,base_rec):
    """exp72 wrapper: Dc cap15 path + RMS guardrail to no-Dc; floor0 incoh. Returns (W0_engine, packed dict fp32, info)."""
    Hf=H.float().to(DEV); diag=Hf.diagonal().clamp_min(0); med=diag.median().clamp_min(1e-12)
    Dc=((diag/med).clamp_min(1.0)**0.25).clamp(max=15.0)
    Ws=Wt.float().to(DEV)*Dc[:,None]; Hs=Hf/Dc[:,None]/Dc[None,:]
    Wqs,comp=incoh_components(Ws.cpu(),Hs.cpu(),C,base_floor=0.0)
    W0=(Wqs.float().to(DEV)/Dc[:,None]).cpu()
    rms0=float(((W0-Wt)**2).mean().sqrt()/Wt.square().mean().sqrt())
    guard=False
    if rms0>1.02*base_rec or rms0>0.36:
        W0,comp=incoh_components(Wt,H,C,base_floor=0.0); Dc=None; guard=True
        rms0=float(((W0-Wt)**2).mean().sqrt()/Wt.square().mean().sqrt())
    pk=dict(idx=comp['idx'],su2=comp['su2'],sv2=comp['sv2'],din=comp['din'],dout=comp['dout'],
            Dc=(None if Dc is None else Dc.cpu()))
    return W0,pk,dict(guardrail_noDc=guard,iter0_rms=rms0,mult_used=comp['mult_used'],diagmean_Hs=comp['diagmean_Hs'])

@torch.no_grad()
def decode_engine(idx,Cf,su2,sv2,Dc,din,dout):
    kk,nb=idx.shape; nn=nb*8
    q=Cf[idx.to(DEV).long().reshape(-1)].reshape(kk,nn)
    y=CQ.preapply_had(q,0); y=y*su2.float().to(DEV)[:,None]; y=y*din.float().to(DEV)[:,None]
    y=CQ.preapply_had(y,1); y=y*sv2.float().to(DEV)[None,:]; y=y*dout.float().to(DEV)[None,:]
    if Dc is not None: y=y/Dc.float().to(DEV)[:,None]
    return y  # GPU fp32 engine [k,n]

@torch.no_grad()
def _derived(Wt,H,su2,sv2,Dc,din,dout):
    """A_r, s_c, C_tgt (encoded target), Henc_diag, Mc_blocks [nb,8,8]."""
    k,n=Wt.shape
    Dc1=torch.ones(k,device=DEV) if Dc is None else Dc.float().to(DEV)
    su2=su2.float().to(DEV); sv2=sv2.float().to(DEV); din=din.float().to(DEV); dout=dout.float().to(DEV)
    A_r=su2*din/Dc1; s_c=sv2*dout
    tmp=Wt.float().to(DEV)*Dc1[:,None]/(dout*sv2)[None,:]
    tmp=CQ.preapply_had(tmp,1); tmp=tmp/(din*su2)[:,None]
    C_tgt=CQ.preapply_had(tmp,0).contiguous()
    Ht=(A_r[:,None]*H.float().to(DEV))*A_r[None,:]
    hdiag=torch.zeros(k,device=DEV)
    for b0 in range(0,k,128):
        B=Ht[b0:b0+128,b0:b0+128]
        hdiag[b0:b0+128]=torch.diagonal(HB@B@HB)
    del Ht
    nb=n//8; Mc=torch.zeros(nb,8,8,device=DEV)
    for b0 in range(0,n,128):
        sB=s_c[b0:b0+128]
        MB=HB@(sB.square()[:,None]*HB)  # Hb diag(s^2) Hb, Hb symmetric
        for j in range(16):
            Mc[b0//8+j]=MB[j*8:(j+1)*8,j*8:(j+1)*8]
    return A_r,s_c,C_tgt,hdiag,Mc

@torch.no_grad()
def bcd_v74_packed(Wt,H,C,ivf,pk,gammas=(0.8,0.4,0.2,0.1),nprobes=(3,3,3),P=4,rms_limit=0.335,K=32,refit_after_pass=-1):
    """Jacobi-in-pass encoded-domain GH-BCD updating ONLY idx. Returns (idx, su2, sv2, trig, sec)."""
    t00=time.time()
    Wt=Wt.float().to(DEV); H=H.float().to(DEV)
    Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    cent,hn2,Cidx,Cvecs,Nbr=ivf['cent'],ivf['half_norm2'],ivf['Cidx'],ivf['Cvecs'],ivf['Nbr']
    idx_cur=pk['idx'].to(DEV).long().clone(); k,nb=idx_cur.shape; n=nb*8
    su2=pk['su2'].float().clone(); sv2=pk['sv2'].float().clone()
    Dc=pk['Dc']; din=pk['din']; dout=pk['dout']
    A_r,s_c,C_tgt,hdiag,Mc=_derived(Wt,H,su2,sv2,Dc,din,dout)
    Wnorm=float(Wt.square().mean().sqrt())
    def phi(Dc_):
        y=CQ.preapply_had(Dc_,0); y=CQ.preapply_had(y,1)
        return A_r[:,None]*y*s_c[None,:]
    def phi_adj(Y):
        y=Y*(A_r[:,None]*s_c[None,:]); y=CQ.preapply_had(y,1)
        return CQ.preapply_had(y,0)
    trig={'revert':0,'accept_passes':0}
    gam=list(gammas)
    for ps in range(P):
        C_cur=Cf[idx_cur.reshape(-1)].reshape(k,n)
        Delta=C_cur-C_tgt
        E=phi(Delta); HE=H@E; del E
        G=2.0*phi_adj(HE); del HE
        lam=gam[min(ps,len(gam)-1)]*float(hdiag.mean())
        hrr_d=hdiag+lam
        idx_start=idx_cur.clone(); C_work=C_cur.clone()
        local=(ps==P-1)
        nprobe=nprobes[min(ps,len(nprobes)-1)]
        for jj in range(nb):
            sl=slice(jj*8,jj*8+8)
            g_b=G[:,sl]; cur=C_work[:,sl].clone()
            Mj=Mc[jj]; mdiag=Mj.diagonal().clamp_min(1e-30)
            q_all=((Cf@Mj)*Cf).sum(-1)
            Mcur=cur@Mj.T
            a_vec=g_b-2.0*hrr_d[:,None]*Mcur
            if local:
                cand_idx=Nbr[idx_cur[:,jj]][:,:K]
                cand_vecs=Cf[cand_idx]
            else:
                tgt=cur-g_b/(2.0*hrr_d[:,None]*mdiag[None,:])
                tn=(tgt.square().mean(1).sqrt()/crms).clamp_min(1e-8)
                sc=torch.mm((tgt/tn[:,None]).half(),cent.T)-hn2[None,:]
                u=sc.topk(nprobe,dim=1).indices
                cand_idx=Cidx[u].reshape(k,-1)
                cand_vecs=Cf[cand_idx]
            dot=torch.bmm(cand_vecs,a_vec.unsqueeze(-1)).squeeze(-1)
            scores=hrr_d[:,None]*q_all[cand_idx]+dot
            kb=scores.argmin(1)
            best_idx=cand_idx.gather(1,kb.view(-1,1)).squeeze(1)
            best_vec=Cf[best_idx]
            dvec=best_vec-cur
            quad=((dvec@Mj)*dvec).sum(-1)
            dJ=hdiag*quad+(dvec*g_b).sum(-1)
            acc=dJ<0
            idx_cur[:,jj]=torch.where(acc,best_idx,idx_cur[:,jj])
            C_work[:,sl]=torch.where(acc.view(-1,1),best_vec,cur)
        W_new=Wt+phi(C_work-C_tgt)
        rms_new=float(((W_new-Wt)**2).mean().sqrt()/Wnorm); del W_new
        if rms_new>rms_limit and ps>0:
            trig['revert']+=1; idx_cur.copy_(idx_start)
            gam=[min(g*2,4.0) for g in gam]
            continue
        if rms_new>rms_limit and ps==0:
            # first pass from over-limit iter0: accept only if RMS improved vs iter0 start
            trig['revert']+=0
            W_start=Wt+phi(Cf[idx_start.reshape(-1)].reshape(k,n)-C_tgt)
            rms_start=float(((W_start-Wt)**2).mean().sqrt()/Wnorm); del W_start
            if rms_new>=rms_start:
                trig['revert']+=1; idx_cur.copy_(idx_start); gam=[min(g*2,4.0) for g in gam]; continue
        trig['accept_passes']+=1
        if ps==refit_after_pass:
            Wdec=decode_engine(idx_cur,Cf,su2,sv2,Dc,din,dout)
            eye=torch.eye(k,device=DEV); Hd=H+eye*0.025*float(H.diagonal().mean())
            _,su2n,sv2n=refit_gpu(Wt,Wdec,Hd,su2.view(k,1),sv2.view(1,n),damping=0.025)
            su2=su2n.view(-1).float(); sv2=sv2n.view(-1).float()
            A_r,s_c,C_tgt,hdiag,Mc=_derived(Wt,H,su2,sv2,Dc,din,dout)
    return idx_cur.cpu(),su2.cpu(),sv2.cpu(),trig,round(time.time()-t00,2)

@torch.no_grad()
def bcd_v74_packed(Wt,H,C,ivf,pk,gammas=(0.8,0.4,0.2,0.1),nprobes=(3,3,3),P=4,rms_limit=0.335,K=32,refit_after_pass=-1):
    """Sequential Gauss-Seidel encoded-domain GH-BCD (redefinition; exact per-jj gradient
    updates dG = 2 phi*(H phi(delta_jj)) on the active 128-col block). Updates ONLY idx."""
    t00=time.time()
    Wt=Wt.float().to(DEV); H=H.float().to(DEV)
    Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    cent,hn2,Cidx,Cvecs,Nbr=ivf['cent'],ivf['half_norm2'],ivf['Cidx'],ivf['Cvecs'],ivf['Nbr']
    idx_cur=pk['idx'].to(DEV).long().clone(); k,nb=idx_cur.shape; n=nb*8
    su2=pk['su2'].float().clone(); sv2=pk['sv2'].float().clone()
    Dc=pk['Dc']; din=pk['din']; dout=pk['dout']
    A_r,s_c,C_tgt,hdiag,Mc=_derived(Wt,H,su2,sv2,Dc,din,dout)
    Wnorm=float(Wt.square().mean().sqrt())
    def phi(Dc_):
        y=CQ.preapply_had(Dc_,0); y=CQ.preapply_had(y,1)
        return A_r[:,None]*y*s_c[None,:]
    def phi_adj(Y):
        y=Y*(A_r[:,None]*s_c[None,:]); y=CQ.preapply_had(y,1)
        return CQ.preapply_had(y,0)
    def rms_of_idx(idx):
        Wnew=Wt+phi(Cf[idx.reshape(-1)].reshape(k,n)-C_tgt)
        r=float(((Wnew-Wt)**2).mean().sqrt()/Wnorm); del Wnew; return r
    trig={'revert':0,'accept_passes':0}
    gam=list(gammas)
    for ps in range(P):
        C_cur=Cf[idx_cur.reshape(-1)].reshape(k,n)
        E=phi(C_cur-C_tgt); HE=H@E; del E
        G=2.0*phi_adj(HE); del HE
        lam=gam[min(ps,len(gam)-1)]*float(hdiag.mean())
        hrr_d=hdiag+lam
        idx_start=idx_cur.clone(); C_work=C_cur.clone()
        rms_start=rms_of_idx(idx_cur)
        local=(ps==P-1); nprobe=nprobes[min(ps,len(nprobes)-1)]
        for jj in range(nb):
            sl=slice(jj*8,jj*8+8)
            g_b=G[:,sl].clone(); cur=C_work[:,sl].clone()
            Mj=Mc[jj]; mdiag=Mj.diagonal().clamp_min(1e-30)
            q_all=((Cf@Mj)*Cf).sum(-1)
            Mcur=cur@Mj.T
            a_vec=g_b-2.0*hrr_d[:,None]*Mcur
            if local:
                cand_idx=Nbr[idx_cur[:,jj]][:,:K]; cand_vecs=Cf[cand_idx]
            else:
                tgt=cur-g_b/(2.0*hrr_d[:,None]*mdiag[None,:])
                tn=(tgt.square().mean(1).sqrt()/crms).clamp_min(1e-8)
                sc=torch.mm((tgt/tn[:,None]).half(),cent.T)-hn2[None,:]
                u=sc.topk(nprobe,dim=1).indices
                cand_idx=Cidx[u].reshape(k,-1); cand_vecs=Cf[cand_idx]
            dot=torch.bmm(cand_vecs,a_vec.unsqueeze(-1)).squeeze(-1)
            scores=hrr_d[:,None]*q_all[cand_idx]+dot
            kb=scores.argmin(1)
            best_idx=cand_idx.gather(1,kb.view(-1,1)).squeeze(1)
            best_vec=Cf[best_idx]
            dvec=best_vec-cur
            quad=((dvec@Mj)*dvec).sum(-1)
            dJ=hdiag*quad+(dvec*g_b).sum(-1)
            acc=dJ<0
            if acc.any():
                idx_cur[:,jj]=torch.where(acc,best_idx,idx_cur[:,jj])
                C_work[:,sl]=torch.where(acc.view(-1,1),best_vec,cur)
                dacc=torch.where(acc.view(-1,1),dvec,torch.zeros_like(dvec))
                D0=CQ.preapply_had(dacc,0)
                rel=(jj%16)*8; b0=jj*8-rel
                U=D0@HB[:,rel:rel+8].T.contiguous()
                U=U*(A_r[:,None]*s_c[b0:b0+128][None,:])
                HU=H@U; del U
                Yc=HU*(A_r[:,None]*s_c[b0:b0+128][None,:]); del HU
                Yh=Yc@HB.T.contiguous(); del Yc
                G[:,b0:b0+128]+=2.0*CQ.preapply_had(Yh,0)
        rms_new=rms_of_idx(idx_cur)
        if rms_new>rms_limit and (ps>0 or rms_new>=rms_start):
            trig['revert']+=1; idx_cur.copy_(idx_start); gam=[min(g*2,4.0) for g in gam]; continue
        trig['accept_passes']+=1
        if ps==refit_after_pass:
            Wdec=decode_engine(idx_cur,Cf,su2,sv2,Dc,din,dout)
            eye=torch.eye(k,device=DEV); Hd=H+eye*0.025*float(H.diagonal().mean())
            _,su2n,sv2n=refit_gpu(Wt,Wdec,Hd,su2.view(k,1),sv2.view(1,n),damping=0.025)
            su2=su2n.view(-1).float(); sv2=sv2n.view(-1).float()
            A_r,s_c,C_tgt,hdiag,Mc=_derived(Wt,H,su2,sv2,Dc,din,dout)
    return idx_cur.cpu(),su2.cpu(),sv2.cpu(),trig,round(time.time()-t00,2)

@torch.no_grad()
def bcd_v74_packed(Wt,H,C,ivf,pk,gammas=(0.8,0.4,0.2,0.1),nprobes=(3,3,3),P=4,rms_limit=0.335,K=32,refit_after_pass=-1):
    """FINAL exp74 packed BCD: sequential jj with exact global dG updates; acceptance requires
    isolated dJ<0 AND block-local Cauchy-Schwarz cross-talk margin (Henc_BB within 128-row blocks);
    pass-level exact-J (at next pass start) and RMS revert safety. Updates ONLY idx (+optional
    1D refit). Empirically safe descent; gains small vs HF BCD (see README audit)."""
    t00=time.time()
    Wt=Wt.float().to(DEV); H=H.float().to(DEV)
    Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    cent,hn2,Cidx,Cvecs,Nbr=ivf['cent'],ivf['half_norm2'],ivf['Cidx'],ivf['Cvecs'],ivf['Nbr']
    idx_cur=pk['idx'].to(DEV).long().clone(); k,nb=idx_cur.shape; n=nb*8
    su2=pk['su2'].float().clone(); sv2=pk['sv2'].float().clone()
    Dc=pk['Dc']; din=pk['din']; dout=pk['dout']
    A_r,s_c,C_tgt,hdiag,Mc=_derived(Wt,H,su2,sv2,Dc,din,dout)
    nrB=k//128
    def _hencB(A_r_):
        Ht=(A_r_[:,None]*H)*A_r_[None,:]
        HB_=torch.stack([HB@Ht[b*128:(b+1)*128,b*128:(b+1)*128]@HB for b in range(nrB)])
        del Ht; return HB_
    HencB=_hencB(A_r)
    Wnorm=float(Wt.square().mean().sqrt())
    def phi(Dc_):
        y=CQ.preapply_had(Dc_,0); y=CQ.preapply_had(y,1)
        return A_r[:,None]*y*s_c[None,:]
    def phi_adj(Y):
        y=Y*(A_r[:,None]*s_c[None,:]); y=CQ.preapply_had(y,1)
        return CQ.preapply_had(y,0)
    def rms_of_idx(idx):
        Wnew=Wt+phi(Cf[idx.reshape(-1)].reshape(k,n)-C_tgt)
        r=float(((Wnew-Wt)**2).mean().sqrt()/Wnorm); del Wnew; return r
    trig={'revert':0,'accept_passes':0,'accepts':0}
    gam=list(gammas); prev_J=None; prev_idx=None
    for ps in range(P):
        C_cur=Cf[idx_cur.reshape(-1)].reshape(k,n)
        E=phi(C_cur-C_tgt); HE=H@E; Jcur=float((E*HE).sum()); del E
        G=2.0*phi_adj(HE); del HE
        if prev_J is not None and Jcur>prev_J:
            trig['revert']+=1; idx_cur.copy_(prev_idx); break
        prev_J=Jcur; prev_idx=idx_cur.clone()
        lam=gam[min(ps,len(gam)-1)]*float(hdiag.mean()); hrr_d=hdiag+lam
        idx_start=idx_cur.clone(); C_work=C_cur.clone()
        rms_start=rms_of_idx(idx_cur)
        local=(ps==P-1); nprobe=nprobes[min(ps,len(nprobes)-1)]
        for jj in range(nb):
            sl=slice(jj*8,jj*8+8)
            g_b=G[:,sl].clone(); cur=C_work[:,sl].clone()
            Mj=Mc[jj]; mdiag=Mj.diagonal(dim1=-2,dim2=-1).clamp_min(1e-30)
            q_all=((Cf@Mj)*Cf).sum(-1); Mcur=cur@Mj.T
            a_vec=g_b-2.0*hrr_d[:,None]*Mcur
            if local:
                cand_idx=Nbr[idx_cur[:,jj]][:,:K]; cand_vecs=Cf[cand_idx]
            else:
                tgt=cur-g_b/(2.0*hrr_d[:,None]*mdiag[None,:])
                tn=(tgt.square().mean(1).sqrt()/crms).clamp_min(1e-8)
                sc=torch.mm((tgt/tn[:,None]).half(),cent.T)-hn2[None,:]
                u=sc.topk(nprobe,dim=1).indices
                cand_idx=Cidx[u].reshape(k,-1); cand_vecs=Cf[cand_idx]
            dot=torch.bmm(cand_vecs,a_vec.unsqueeze(-1)).squeeze(-1)
            scores=hrr_d[:,None]*q_all[cand_idx]+dot
            kb=scores.argmin(1)
            best_idx=cand_idx.gather(1,kb.view(-1,1)).squeeze(1)
            best_vec=Cf[best_idx]
            dvec=best_vec-cur; quad=((dvec@Mj)*dvec).sum(-1)
            dJ=hdiag*quad+(dvec*g_b).sum(-1)
            sq=quad.clamp_min(0).sqrt()
            pen=sq*((HencB.abs()@sq.view(nrB,128).unsqueeze(-1)).squeeze(-1).reshape(k)-hdiag*sq)
            acc=(dJ+pen)<0
            trig['accepts']+=int(acc.sum())
            if acc.any():
                idx_cur[:,jj]=torch.where(acc,best_idx,idx_cur[:,jj])
                C_work[:,sl]=torch.where(acc.view(-1,1),best_vec,cur)
                dacc=torch.where(acc.view(-1,1),dvec,torch.zeros_like(dvec))
                D0=CQ.preapply_had(dacc,0)
                rel=(jj%16)*8; b0=jj*8-rel
                U=D0@HB[:,rel:rel+8].T.contiguous()
                U=U*(A_r[:,None]*s_c[b0:b0+128][None,:])
                HU=H@U; del U
                Yc=HU*(A_r[:,None]*s_c[b0:b0+128][None,:]); del HU
                Yh=Yc@HB.T.contiguous(); del Yc
                G[:,b0:b0+128]+=2.0*CQ.preapply_had(Yh,0)
        rms_new=rms_of_idx(idx_cur)
        if rms_new>rms_limit and (ps>0 or rms_new>=rms_start):
            trig['revert']+=1; idx_cur.copy_(idx_start); gam=[min(g*2,4.0) for g in gam]; continue
        trig['accept_passes']+=1
        if ps==refit_after_pass:
            Wdec=decode_engine(idx_cur,Cf,su2,sv2,Dc,din,dout)
            eye=torch.eye(k,device=DEV); Hd=H+eye*0.025*float(H.diagonal().mean())
            _,su2n,sv2n=refit_gpu(Wt,Wdec,Hd,su2.view(k,1),sv2.view(1,n),damping=0.025)
            su2=su2n.view(-1).float(); sv2=sv2n.view(-1).float()
            A_r,s_c,C_tgt,hdiag,Mc=_derived(Wt,H,su2,sv2,Dc,din,dout); HencB=_hencB(A_r)
    return idx_cur.cpu(),su2.cpu(),sv2.cpu(),trig,round(time.time()-t00,2)
