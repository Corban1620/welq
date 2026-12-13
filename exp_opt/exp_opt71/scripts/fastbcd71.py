"""exp66 fast BCD + per-pass RMS checkpoint + annealed gamma (diag-only Hreg update)."""
import torch, sys, time
sys.path[:0]=['../exp_opt71/scripts','../exp_opt66/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
DEV='cuda:0'

@torch.no_grad()
def bcd_v71(Wm,What0,Hcal,C,ivf,gammas=(0.40,0.20,0.10,0.05),nprobes=(3,2,2),P=4,local_last=True,
            rms_limit=0.335,K=32,S=32):
    inn=Wm.shape[1]; B=inn//8; M=Wm.shape[0]
    traces=torch.stack([Hcal[b:b+8,b:b+8].diagonal().sum() for b in range(0,inn,8)])
    border=torch.argsort(traces,descending=True)
    colperm=torch.cat([torch.arange(int(b)*8,int(b)*8+8,device=DEV) for b in border])
    W=Wm[:,colperm].clone(); What=What0[:,colperm].clone()
    Hr=Hcal[colperm][:,colperm].clone()
    base_diag=Hr.diagonal().clone()
    crms=float(C.float().square().mean().sqrt()); Cf=C.float()
    cent,hn2,Cidx,Cvecs,Cvalid,Nbr=ivf['cent'],ivf['half_norm2'],ivf['Cidx'],ivf['Cvecs'],ivf['Cvalid'],ivf['Nbr']
    idx_cur=torch.full((M,B),-1,dtype=torch.int64,device=DEV)
    Wnorm=float(W.square().mean().sqrt())
    def rms_of(Q): return float(((Q-W)**2).mean().sqrt()/Wnorm)
    trig={'proactive':0,'revert':0}
    gammas=list(gammas)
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
                qall=((Cf@Hbb)*Cf).sum(-1)
                a_vec=Eb@Hbb+Gb
                a_scale=a_vec.abs().amax(dim=-1,keepdim=True).clamp_min(1e-8)
                a_unit=(a_vec/a_scale).to(torch.float16)
                dch=torch.zeros_like(Eb); newidx=idx_cur[:,bi].clone()
                for r0 in range(0,M,4096):
                    r1=min(r0+4096,M)
                    if local_only:
                        cand_idx=Nbr[idx_cur[r0:r1,bi]][:, :K]
                        cand_vecs=C[cand_idx].half()
                    else:
                        sc=torch.mm((cstar[r0:r1]/s[r0:r1,None]).half(),cent.T)-hn2[None,:]
                        u=sc.topk(nprobe,dim=1).indices
                        cand_idx=Cidx[u].reshape(r1-r0,-1)
                        cand_vecs=Cvecs[u].reshape(r1-r0,-1,8)
                    cand_q=qall[cand_idx]
                    dot_a=torch.bmm(cand_vecs,a_unit[r0:r1].unsqueeze(-1)).squeeze(-1).float()*a_scale[r0:r1]
                    scores=s[r0:r1].square()[:,None]*cand_q-2.0*s[r0:r1][:,None]*dot_a
                    kb=scores.argmin(1); best_idx=cand_idx.gather(1,kb.view(-1,1)).squeeze(1)
                    dc=s[r0:r1,None]*Cf[best_idx]-Eb[r0:r1]
                    dJ=-2.0*(dc*Gb[r0:r1]).sum(-1)+((dc@Hbb)*dc).sum(-1)
                    acc=dJ<0
                    dch[r0:r1]=torch.where(acc.view(-1,1),dc,torch.zeros_like(dc))
                    newidx[r0:r1]=torch.where(acc,best_idx,newidx[r0:r1])
                What[:,b:b+8]+=dch; Dtile[:,jj*8:jj*8+8]=dch; idx_cur[:,bi]=newidx
                if jj<se-sb-1:
                    Gtile[:,(jj+1)*8:]-=dch@Htile[jj*8:jj*8+8,(jj+1)*8:]
            G-=Dtile@Hr[c0:c1,:]
        return G
    for ps in range(P):
        cur=rms_of(What)
        if ps==2 and cur>rms_limit-0.012:
            gammas[2]=max(gammas[2],0.16)
            if len(gammas)>3: gammas[3]=max(gammas[3],0.12)
            trig['proactive']+=1
        if ps==3 and cur>rms_limit-0.006:
            gammas[3]=max(gammas[3],0.15); trig['proactive']+=1
        gamma=gammas[min(ps,len(gammas)-1)]
        lam=gamma*float(base_diag.mean())
        Hr.diagonal().copy_(base_diag+lam)
        invs=torch.linalg.inv(torch.stack([Hr[b:b+8,b:b+8] for b in range(0,inn,8)]))
        What_best=What.clone(); idx_best=idx_cur.clone()
        local_only=bool(local_last and ps==P-1)
        nprobe=nprobes[min(ps,len(nprobes)-1)] if nprobes else 3
        G=(W-What)@Hr
        G=run_pass(Hr,invs,G,local_only,nprobe)
        if rms_of(What)>rms_limit:
            trig['revert']+=1
            What.copy_(What_best); idx_cur.copy_(idx_best)
            if ps>=P-2:
                gprev=gammas[min(ps-1,len(gammas)-1)] if ps>0 else gamma
                gsafe=max(0.20,0.5*(gprev+gamma))
                lam2=gsafe*float(base_diag.mean()); Hr.diagonal().copy_(base_diag+lam2)
                invs2=torch.linalg.inv(torch.stack([Hr[b:b+8,b:b+8] for b in range(0,inn,8)]))
                G2=(W-What)@Hr
                run_pass(Hr,invs2,G2,True,nprobe)
                if rms_of(What)>rms_limit:
                    What.copy_(What_best); idx_cur.copy_(idx_best); break
    invperm=torch.empty_like(colperm); invperm[colperm]=torch.arange(inn,device=DEV)
    return What[:,invperm].contiguous(), trig
