"""Overlapping-Voronoi direct lookup + scalar q_all GH-BCD (exp65)."""
import torch, sys
sys.path[:0]=['../exp_opt65/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8
DEV='cuda:0'

@torch.no_grad()
def build_voronoi(C,nc=4096,K=32,iters=15):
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
    # exact K nearest codebook vectors per centroid (overlapping)
    cn=Cf.square().sum(-1)
    Cidx=torch.empty(nc,K,dtype=torch.int64,device=DEV)
    for s in range(0,nc,1024):
        d=torch.addmm(cn[None,:],cent[s:s+1024],Cf.T,beta=1.0,alpha=-2.0)
        Cidx[s:s+1024]=d.topk(K,dim=1,largest=False).indices
    Cvecs=C[Cidx].half()
    return dict(cent=cent.half(),half_norm2=(cent.float().square().sum(-1)*0.5).half(),
                Cidx=Cidx,Cvecs=Cvecs,nc=nc,K=K)

@torch.no_grad()
def voronoi_lookup(xn,vi):
    """xn (M,8) float -> u (M,), cand_idx (M,K), cand_vecs (M,K,8) fp16."""
    sc=torch.mm(xn.half(),vi['cent'].T)-vi['half_norm2'][None,:]
    u=sc.argmax(-1)
    return u, vi['Cidx'][u], vi['Cvecs'][u]

@torch.no_grad()
def bcd_v65(Wm,What0,Hcal,C,vi,gamma=0.20,P=3,K=32,S=32,S_sim=1):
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
    Cf=C.float()
    idx_cur=torch.full((M,B),-1,dtype=torch.int64,device=DEV)
    Kuse=min(K,vi['K'])
    for ps in range(P):
        for sb in range(0,B,S):
            se=min(sb+S,B); c0,c1=sb*8,se*8
            Gtile=G[:,c0:c1].clone()
            Dtile=torch.zeros_like(Gtile)
            Htile=Hr[c0:c1,c0:c1]
            js=list(range(se-sb))
            for s0 in range(0,len(js),S_sim):
                sim=js[s0:s0+S_sim]; ns=len(sim)
                # gather blocks: Eb/Gb for sim blocks -> (ns*M,8)
                Eb_list=[]; Gb_list=[]
                for jj in sim:
                    Eb_list.append(What[:,(sb+jj)*8:(sb+jj)*8+8]); Gb_list.append(Gtile[:,jj*8:jj*8+8])
                Eb=torch.cat(Eb_list,0); Gb=torch.cat(Gb_list,0)
                Hbb_all=torch.stack([Hr[(sb+jj)*8:(sb+jj)*8+8,(sb+jj)*8:(sb+jj)*8+8] for jj in sim])
                inv_all=torch.stack([invs[sb+jj] for jj in sim])
                cstar=Eb+torch.einsum('mbi,bij->mbj',Gb.unsqueeze(0).expand(ns,-1,-1,-1).reshape(ns,M,8) if False else Gb.view(ns,M,8),inv_all) if False else Eb+torch.bmm(Gb.view(ns,M,8),inv_all).reshape(ns*M,8)
                s=(cstar.square().mean(1).sqrt()/crms).clamp_min(1e-8)
                u,cand_idx,cand_vecs=voronoi_lookup(cstar/s[:,None],vi)
                cand_idx=cand_idx[:, :Kuse]; cand_vecs=cand_vecs[:, :Kuse]
                # choose per row-block
                deltas=[]; newidxs=[]
                for ii,jj in enumerate(sim):
                    Eb_i=Eb[ii*M:(ii+1)*M]; Gb_i=Gb[ii*M:(ii+1)*M]
                    cand_i=cand_vecs[ii*M:(ii+1)*M].float()*s[ii*M:(ii+1)*M][:,None,None]
                    delta_i=cand_i-Eb_i[:,None,:]
                    Hbb=Hbb_all[ii]
                    dJ=-2.0*(delta_i*Gb_i[:,None,:]).sum(-1)+torch.einsum('nki,ij,nkj->nk',delta_i,Hbb,delta_i)
                    kb=dJ.argmin(1); best=dJ.gather(1,kb.view(-1,1)).squeeze(1)
                    dch=delta_i.gather(1,kb.view(-1,1,1).expand(-1,1,8)).squeeze(1)
                    nidx=cand_idx[ii*M:(ii+1)*M].gather(1,kb.view(-1,1)).squeeze(1)
                    acc=best<0
                    dch=torch.where(acc.view(-1,1),dch,torch.zeros_like(dch))
                    deltas.append(dch); newidxs.append(torch.where(acc,nidx,idx_cur[:,sb+jj]))
                # apply sim batch: What/Dtile/idx, then one Gtile update for remaining cols
                for ii,jj in enumerate(sim):
                    What[:,(sb+jj)*8:(sb+jj)*8+8]=Eb_list[ii]+deltas[ii]
                    Dtile[:,jj*8:jj*8+8]=deltas[ii]
                    idx_cur[:,sb+jj]=newidxs[ii]
                rem0=(s0+ns)*8
                if rem0< (se-sb)*8:
                    Dsim=torch.cat(deltas,1)                     # (M, ns*8) in sim order = contiguous cols
                    Gtile[:,rem0:]-=Dsim@Htile[s0*8:rem0, rem0:]
            G-=Dtile@Hr[c0:c1,:]
    invperm=torch.empty_like(colperm); invperm[colperm]=torch.arange(inn,device=DEV)
    return What[:,invperm].contiguous()
