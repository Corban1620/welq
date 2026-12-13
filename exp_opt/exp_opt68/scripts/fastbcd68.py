"""Exact S_sim=1 GH-BCD with overlapping packed IVF + scalar q_all scoring."""
import torch, sys, time
sys.path[:0]=['../exp_opt66/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8
DEV='cuda:0'

@torch.no_grad()
def build_balanced_ivf(C,nc,cap,iters=15):
    Cf=C.float()
    cent=Cf[torch.randperm(Cf.shape[0],device=DEV)[:nc]].clone()
    a=torch.empty(Cf.shape[0],dtype=torch.int64,device=DEV)
    for _ in range(iters):
        for s in range(0,Cf.shape[0],8192):
            xb=Cf[s:s+8192]
            d=xb.square().sum(-1)[:,None]-2*xb@cent.T+cent.square().sum(-1)[None,:]
            a[s:s+8192]=d.argmin(-1)
        for j in range(nc):
            m=a==j
            if m.any(): cent[j]=Cf[m].mean(0)
    # balanced assignment: greedy by distance margin with capacity cap
    # exact distances (65536 x Nc) chunked; assign in order of least regret
    cn=Cf.square().sum(-1)
    counts=torch.zeros(nc,dtype=torch.int64,device=DEV)
    assign=torch.full((Cf.shape[0],),-1,dtype=torch.int64,device=DEV)
    # process in chunks: for each chunk, repeatedly take argmin pairs respecting remaining capacity
    remaining=list(range(Cf.shape[0]))
    # Simple iterative: assign chunk-wise argmin, then fix overflows to nearest non-full (few passes)
    for s in range(0,Cf.shape[0],8192):
        xb=Cf[s:s+8192]
        d=xb.square().sum(-1)[:,None]-2*xb@cent.T+cent.square().sum(-1)[None,:]
        assign[s:s+8192]=d.argmin(-1)
    for _ in range(6):
        counts=torch.bincount(assign,minlength=nc)
        over=torch.where(counts>cap)[0]
        if len(over)==0: break
        for j in over.tolist():
            idx=torch.where(assign==j)[0]
            d=((Cf[idx]-cent[j])**2).sum(-1)
            mv=idx[torch.topk(d,int(counts[j])-cap,largest=True).indices]
            dd=Cf[mv].square().sum(-1)[:,None]-2*Cf[mv]@cent.T+cent.square().sum(-1)[None,:]
            dd[:,counts>=cap]=float('inf')
            assign[mv]=dd.argmin(-1)
    counts=torch.bincount(assign,minlength=nc); Lmax=int(counts.max())
    Cidx=torch.zeros(nc,Lmax,dtype=torch.int64,device=DEV)
    Cvecs=torch.zeros(nc,Lmax,8,dtype=torch.half,device=DEV)
    Cvalid=torch.full((nc,Lmax),1e9,dtype=torch.float32,device=DEV)
    order=torch.argsort(assign,stable=True); sa=assign[order]
    offs=torch.cat([torch.zeros(1,dtype=torch.int64,device=DEV),counts.cumsum(0)[:-1]])
    dest=torch.arange(Cf.shape[0],device=DEV)-offs[sa]
    Cidx[sa,dest]=order; Cvecs[sa,dest]=Cf[order].half(); Cvalid[sa,dest]=0.0
    # exact 32-NN graph
    Nbr=torch.empty(Cf.shape[0],32,dtype=torch.int64,device=DEV)
    for s in range(0,Cf.shape[0],4096):
        d=torch.addmm(cn[None,:],Cf[s:s+4096],Cf.T,beta=1.0,alpha=-2.0)
        Nbr[s:s+4096]=d.topk(32,dim=1,largest=False).indices
    return dict(cent=cent.half(),half_norm2=(cent.float().square().sum(-1)*0.5).half(),
                Cidx=Cidx,Cvecs=Cvecs,Cvalid=Cvalid,Nbr=Nbr,nc=nc,Lmax=Lmax)

@torch.no_grad()
def bcd_v68(Wm,What0,Hcal,C,ivf,gammas=(0.20,),P=3,mode='3G',nprobe=3,S=32,K=32,refit_clamp=None,Ccross=None):
    t_setup=time.perf_counter()
    inn=Wm.shape[1]; B=inn//8; M=Wm.shape[0]
    traces=torch.stack([Hcal[b:b+8,b:b+8].diagonal().sum() for b in range(0,inn,8)])
    border=torch.argsort(traces,descending=True)
    colperm=torch.cat([torch.arange(int(b)*8,int(b)*8+8,device=DEV) for b in border])
    W=Wm[:,colperm].clone(); What=What0[:,colperm].clone()
    s_init=What.square().mean(1).sqrt().clamp_min(1e-12); s_cur=s_init.clone()
    crms=float(C.float().square().mean().sqrt())
    Cf=C.float()
    idx_cur=torch.full((M,B),-1,dtype=torch.int64,device=DEV)
    setup_ms=round((time.perf_counter()-t_setup)*1000,1)
    pass_ms=[]
    cent,hn2,Cidx,Cvecs,Cvalid,Nbr=ivf['cent'],ivf['half_norm2'],ivf['Cidx'],ivf['Cvecs'],ivf['Cvalid'],ivf['Nbr']
    for ps in range(P):
        tp=time.perf_counter()
        _gam=gammas[min(ps,len(gammas)-1)]
        _lam=_gam*float(Hcal.diagonal().mean())
        Hreg=Hcal+_lam*torch.eye(Hcal.shape[0],device=DEV)
        Hr=Hreg[colperm][:,colperm]
        invs=torch.linalg.inv(torch.stack([Hr[b:b+8,b:b+8] for b in range(0,inn,8)]))
        if Ccross is not None:
            G=(Ccross[:,colperm]+_lam*W)-What@Hr
        else:
            G=(W-What)@Hr
        local_only = (mode=='2G1L' and ps==P-1) or (mode=='2G' and ps>=2)
        for sb in range(0,B,S):
            se=min(sb+S,B); c0,c1=sb*8,se*8
            Gtile=G[:,c0:c1].clone(); Dtile=torch.zeros_like(Gtile); Htile=Hr[c0:c1,c0:c1]
            for jj in range(se-sb):
                bi=sb+jj; b=bi*8
                Eb=What[:,b:b+8]; Gb=Gtile[:,jj*8:jj*8+8]
                cstar=Eb+Gb@invs[bi]
                s=(cstar.square().mean(1).sqrt()/crms).clamp_min(1e-8)
                Hbb=Hr[b:b+8,b:b+8]
                qall=((Cf@Hbb)*Cf).sum(-1)
                a_vec=Eb@Hbb+Gb
                a_scale=a_vec.abs().amax(dim=-1,keepdim=True).clamp_min(1e-8)
                a_unit=(a_vec/a_scale).to(torch.float16)
                dch=torch.zeros_like(Eb); newidx=idx_cur[:,bi].clone()
                for r0 in range(0,M,4096):
                    r1=min(r0+4096,M); m=r1-r0
                    if local_only:
                        cand_idx=Nbr[idx_cur[r0:r1,bi]][:, :K]
                        cand_vecs=C[cand_idx].half()
                    else:
                        sc=torch.mm((cstar[r0:r1]/s[r0:r1,None]).half(),cent.T)-hn2[None,:]
                        u=sc.topk(nprobe,dim=1).indices
                        cand_idx=Cidx[u].reshape(m,-1)
                        cand_vecs=Cvecs[u].reshape(m,-1,8)
                    cand_q=qall[cand_idx]
                    dot_a=torch.bmm(cand_vecs,a_unit[r0:r1].unsqueeze(-1)).squeeze(-1).float()*a_scale[r0:r1]
                    scores=s[r0:r1].square()[:,None]*cand_q-2.0*s[r0:r1][:,None]*dot_a
                    kb=scores.argmin(1)
                    best_idx=cand_idx.gather(1,kb.view(-1,1)).squeeze(1)
                    dc=s[r0:r1,None]*Cf[best_idx]-Eb[r0:r1]
                    dJ=-2.0*(dc*Gb[r0:r1]).sum(-1)+((dc@Hbb)*dc).sum(-1)
                    acc=dJ<0
                    dch[r0:r1]=torch.where(acc.view(-1,1),dc,torch.zeros_like(dc))
                    newidx[r0:r1]=torch.where(acc,best_idx,newidx[r0:r1])
                What[:,b:b+8]+=dch; Dtile[:,jj*8:jj*8+8]=dch; idx_cur[:,bi]=newidx
                if jj<se-sb-1:
                    Gtile[:,(jj+1)*8:]-=dch@Htile[jj*8:jj*8+8,(jj+1)*8:]
            G-=Dtile@Hr[c0:c1,:]
        if refit_clamp is not None:
            lo,hi=refit_clamp
            Wu=What/s_cur[:,None]
            s_new=((W@Hr)*Wu).sum(1)/(((Wu@Hr)*Wu).sum(1)+1e-12)
            s_new=s_new.clamp(lo*s_init,hi*s_init)
            What=What*(s_new/s_cur)[:,None]; s_cur=s_new
        pass_ms.append(round((time.perf_counter()-tp)*1000,1))
    invperm=torch.empty_like(colperm); invperm[colperm]=torch.arange(inn,device=DEV)
    return What[:,invperm].contiguous(), setup_ms, pass_ms
