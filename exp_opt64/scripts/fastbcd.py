"""Optimized GH-BCD: permutation + super-block lazy-G + compact IVF-1024."""
import torch, sys
sys.path[:0]=['../exp_opt64/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8
DEV='cuda:0'

@torch.no_grad()
def build_ivf1024(C,nc=1024,iters=15,cap=96):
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
    # assignments with cap: iterate clusters descending? simple greedy by distance margin
    counts=torch.bincount(a,minlength=nc)
    over=(counts>cap)
    if over.any():
        excess=[]
        for j in torch.where(over)[0].tolist():
            idx=torch.where(a==j)[0]
            d=((Cf[idx]-cent[j])**2).sum(-1)
            k=int(counts[j])-cap
            excess.append(idx[torch.topk(d,k,largest=True).indices])
        excess=torch.cat(excess)
        # assign excess to nearest non-full centroid (respect cap)
        rem=counts.clone()
        for s in range(0,len(excess),4096):
            xb=Cf[excess[s:s+4096]]
            d=xb.square().sum(-1)[:,None]-2*xb@cent.T+cent.square().sum(-1)[None,:]
            d[:,rem>=cap]=float('inf')
            # greedy sequential within chunk: assign one by one is costly; use argmin then fix overflows iteratively
            a[excess[s:s+4096]]=d.argmin(-1)
            rem=torch.bincount(a,minlength=nc)
        # final overflow pass (rare): move remaining excess to least-full nearest
        for _ in range(3):
            counts=torch.bincount(a,minlength=nc); over=(counts>cap)
            if not over.any(): break
            for j in torch.where(over)[0].tolist():
                idx=torch.where(a==j)[0]; d=((Cf[idx]-cent[j])**2).sum(-1)
                k=int(counts[j])-cap; mv=idx[torch.topk(d,k,largest=True).indices]
                dd=Cf[mv].square().sum(-1)[:,None]-2*Cf[mv]@cent.T+cent.square().sum(-1)[None,:]
                dd[:,counts>=cap]=float('inf'); a[mv]=dd.argmin(-1)
    counts=torch.bincount(a,minlength=nc); Lmax=int(counts.max())
    Cidx=torch.full((nc,Lmax),-1,dtype=torch.int64,device=DEV)
    Cmem=torch.zeros(nc,Lmax,8,dtype=torch.half,device=DEV)
    order=torch.argsort(a,stable=True); sa=a[order]
    offs=torch.cat([torch.zeros(1,dtype=torch.int64,device=DEV),counts.cumsum(0)[:-1]])
    dest=torch.arange(Cf.shape[0],device=DEV)-offs[sa]
    Cidx[sa,dest]=order; Cmem[sa,dest]=Cf[order].half()
    cn=Cf.square().sum(-1)
    Nbr=torch.empty(Cf.shape[0],32,dtype=torch.int64,device=DEV)
    for s in range(0,Cf.shape[0],4096):
        d=torch.addmm(cn[None,:],Cf[s:s+4096],Cf.T,beta=1.0,alpha=-2.0)
        Nbr[s:s+4096]=d.topk(32,dim=1,largest=False).indices
    return dict(cent=cent,Cidx=Cidx,Cmem=Cmem,mask=(Cidx<0),Nbr=Nbr,nc=nc,Lmax=Lmax)

@torch.no_grad()
def ivf_argmin(xn,ivf,nprobe=4,chunk=2048):
    out=torch.empty(xn.shape[0],dtype=torch.int64,device=xn.device)
    cent,Cidx,Cmem,mask=ivf['cent'],ivf['Cidx'],ivf['Cmem'],ivf['mask']
    for s in range(0,xn.shape[0],chunk):
        xb=xn[s:s+chunk]
        cl=(xb@cent.T).topk(nprobe,dim=1).indices
        mem=Cidx[cl]; cand=Cmem[cl].float()
        d=((cand-xb[:,None,None,:])**2).sum(-1).masked_fill(mask[cl],float('inf'))
        j=d.reshape(d.shape[0],-1).argmin(1)
        out[s:s+chunk]=mem.reshape(mem.shape[0],-1).gather(1,j.view(-1,1)).squeeze(1)
    return out

@torch.no_grad()
def bcd_fast2(Wm,What0,Hcal,C,ivf,gamma=0.20,P=3,K=32,local_after_first=True,S=32,nprobe=4):
    lam=gamma*float(Hcal.diagonal().mean())
    Hreg=Hcal+lam*torch.eye(Hcal.shape[0],device=DEV)
    inn=Wm.shape[1]; B=inn//8; M=Wm.shape[0]
    traces=torch.stack([Hcal[b:b+8,b:b+8].diagonal().sum() for b in range(0,inn,8)])
    border=torch.argsort(traces,descending=True)
    colperm=torch.cat([torch.arange(int(b)*8,int(b)*8+8,device=DEV) for b in border])
    W=Wm[:,colperm].clone(); What=What0[:,colperm].clone()
    Hr=Hreg[colperm][:,colperm]
    invs=torch.linalg.inv(torch.stack([Hr[b:b+8,b:b+8] for b in range(0,inn,8)]))
    G=(W-What)@Hr
    crms=float(C.float().square().mean().sqrt())
    idx_cur=torch.full((M,B),-1,dtype=torch.int64,device=DEV)
    Nbr=ivf['Nbr']
    for ps in range(P):
        local_only = local_after_first and ps>0
        for sb in range(0,B,S):
            se=min(sb+S,B); c0,c1=sb*8,se*8
            Gtile=G[:,c0:c1].clone()
            Dtile=torch.zeros_like(Gtile)
            Htile=Hr[c0:c1,c0:c1]
            for j in range(se-sb):
                bi=sb+j; b=bi*8
                Eb=What[:,b:b+8]; Gb=Gtile[:,j*8:j*8+8]
                cstar=Eb+Gb@invs[bi]
                s=(cstar.square().mean(1).sqrt()/crms).clamp_min(1e-8)
                if local_only:
                    cand_idx=Nbr[idx_cur[:,bi]][:, :K]
                else:
                    istar=ivf_argmin(cstar/s[:,None],ivf,nprobe)
                    cand_idx=Nbr[istar][:, :K]
                cand=C[cand_idx].float()*s[:,None,None]
                delta=cand-Eb[:,None,:]
                Hbb=Hr[b:b+8,b:b+8]
                dJ=-2.0*(delta*Gb[:,None,:]).sum(-1)+torch.einsum('nki,ij,nkj->nk',delta,Hbb,delta)
                kb=dJ.argmin(1); best=dJ.gather(1,kb.view(-1,1)).squeeze(1)
                dch=delta.gather(1,kb.view(-1,1,1).expand(-1,1,8)).squeeze(1)
                newidx=cand_idx.gather(1,kb.view(-1,1)).squeeze(1)
                acc=best<0
                dch=torch.where(acc.view(-1,1),dch,torch.zeros_like(dch))
                idx_cur[:,bi]=torch.where(acc,newidx,idx_cur[:,bi])
                What[:,b:b+8]+=dch
                Dtile[:,j*8:j*8+8]=dch
                if j<se-sb-1:
                    Gtile[:,(j+1)*8:]-=dch@Htile[j*8:j*8+8,(j+1)*8:]
            G-=Dtile@Hr[c0:c1,:]
    invperm=torch.empty_like(colperm); invperm[colperm]=torch.arange(inn,device=DEV)
    return What[:,invperm].contiguous()
