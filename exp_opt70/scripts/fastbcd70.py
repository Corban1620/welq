"""GH-BCD with per-pass RMS checkpoint + annealed gamma + local polish pass."""
import torch, sys
sys.path[:0]=['../exp_opt70/scripts','../exp_opt66/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
DEV='cuda:0'

@torch.no_grad()
def bcd_v70(Wm,What0,Hcal,C,ivf,gammas=(0.20,),nprobes=(3,),P=3,local_last=False,
            rms_limit=0.335,K=32,S=32):
    inn=Wm.shape[1]; B=inn//8; M=Wm.shape[0]
    traces=torch.stack([Hcal[b:b+8,b:b+8].diagonal().sum() for b in range(0,inn,8)])
    border=torch.argsort(traces,descending=True)
    colperm=torch.cat([torch.arange(int(b)*8,int(b)*8+8,device=DEV) for b in border])
    W=Wm[:,colperm].clone(); What=What0[:,colperm].clone()
    crms=float(C.float().square().mean().sqrt()); Cf=C.float()
    idx_cur=torch.full((M,B),-1,dtype=torch.int64,device=DEV)
    cent,hn2,Cidx,Cvecs,Cvalid,Nbr=ivf['cent'],ivf['half_norm2'],ivf['Cidx'],ivf['Cvecs'],ivf['Cvalid'],ivf['Nbr']
    Wnorm=float(W.square().mean().sqrt())
    def rms_of(Q): return float(((Q-W)**2).mean().sqrt()/Wnorm)
    def run_pass(Hr,invs,G,local_only,nprobe):
        for sb in range(0,B,S):
            se=min(sb+S,B); c0,c1=sb*8,se*8
            Gtile=G[:,c0:c1].clone(); Dtile=torch.zeros_like(Gtile); Htile=Hr[c0:c1,c0:c1]
            for jj in range(se-sb):
                bi=sb+jj; b=bi*8
                Eb=What[:,b:b+8]; Gb=Gtile[:,jj*8:jj*8+8]
                cstar=Eb+Gb@invs[bi]
                s=(cstar.square().mean(1).sqrt()/crms).clamp_min(1e-8)
                Hbb=Hr[b:b+8,b:b+8]
                dch=torch.zeros_like(Eb); newidx=idx_cur[:,bi].clone()
                for r0 in range(0,M,4096):
                    r1=min(r0+4096,M)
                    if local_only:
                        cand_idx=Nbr[idx_cur[r0:r1,bi]][:, :K]
                    else:
                        sc=torch.mm((cstar[r0:r1]/s[r0:r1,None]).half(),cent.T)-hn2[None,:]
                        u=sc.topk(nprobe,dim=1).indices
                        cand_idx=Cidx[u].reshape(r1-r0,-1)
                    cand=C[cand_idx].float()*s[r0:r1,None,None]
                    delta=cand-Eb[r0:r1][:,None,:]
                    dJ=-2.0*(delta*Gb[r0:r1][:,None,:]).sum(-1)+torch.einsum('nki,ij,nkj->nk',delta,Hbb,delta)
                    kb=dJ.argmin(1); best=dJ.gather(1,kb.view(-1,1)).squeeze(1)
                    dc=delta.gather(1,kb.view(-1,1,1).expand(-1,1,8)).squeeze(1)
                    nidx=cand_idx.gather(1,kb.view(-1,1)).squeeze(1)
                    acc=best<0
                    dch[r0:r1]=torch.where(acc.view(-1,1),dc,torch.zeros_like(dc))
                    newidx[r0:r1]=torch.where(acc,nidx,newidx[r0:r1])
                What[:,b:b+8]+=dch; Dtile[:,jj*8:jj*8+8]=dch; idx_cur[:,bi]=newidx
                if jj<se-sb-1:
                    Gtile[:,(jj+1)*8:]-=dch@Htile[jj*8:jj*8+8,(jj+1)*8:]
            G-=Dtile@Hr[c0:c1,:]
        return G
    def setup(gamma):
        lam=gamma*float(Hcal.diagonal().mean())
        Hreg=Hcal+lam*torch.eye(Hcal.shape[0],device=DEV)
        Hr=Hreg[colperm][:,colperm]
        invs=torch.linalg.inv(torch.stack([Hr[b:b+8,b:b+8] for b in range(0,inn,8)]))
        return Hr,invs
    triggered=0
    for ps in range(P):
        gamma=gammas[min(ps,len(gammas)-1)]; nprobe=nprobes[min(ps,len(nprobes)-1)]
        local_only=bool(local_last and ps==P-1)
        What_best=What.clone(); idx_best=idx_cur.clone()
        Hr,invs=setup(gamma); G=(W-What)@Hr
        G=run_pass(Hr,invs,G,local_only,nprobe)
        if rms_of(What)>rms_limit:
            triggered+=1
            What.copy_(What_best); idx_cur.copy_(idx_best)
            gprev=gammas[min(ps-1,len(gammas)-1)] if ps>0 else gamma
            gsafe=max(0.20,0.5*(gprev+gamma))
            Hr2,invs2=setup(gsafe); G2=(W-What)@Hr2
            G2=run_pass(Hr2,invs2,G2,local_only,nprobe)
            if rms_of(What)>rms_limit:
                What.copy_(What_best); idx_cur.copy_(idx_best)
                break
    invperm=torch.empty_like(colperm); invperm[colperm]=torch.arange(inn,device=DEV)
    return What[:,invperm].contiguous(), triggered
