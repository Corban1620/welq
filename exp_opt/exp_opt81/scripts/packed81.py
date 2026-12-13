"""exp81: paired intra-group (-1,+1) shell-exchange pass (post-BCD, K17_sub feasible)."""
import sys,os,torch,time
sys.path[:0]=['../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from packed78 import R241, KR
from e8lib77 import DEV

@torch.no_grad()
def exchange_pass(V,k_cur,U_star,H_reg,ALLOWED,G=4):
    """One paired shell-exchange sweep over boundary groups (sum k>=16)."""
    t00=time.time()
    M,N=V.shape; nb=N//8; ng=nb//G
    V=V.clone(); kk=k_cur.clone()
    Gm=(U_star-V)@H_reg
    J0=float(-((V-U_star)*Gm).sum())
    gk=kk.reshape(M,ng,G).sum(-1).int()
    boundary=(gk>=16)
    acc_groups=0; tot_groups=M*ng
    for gi in range(ng):
        c0=gi*G*8; c1=(gi+1)*G*8
        kk_g=kk[:,gi*G:(gi+1)*G].int()
        dJ_down=[]; d_down=[]; dJ_up=[]; d_up=[]
        for b in range(G):
            bi=gi*G+b; bc=bi*8
            Eb=V[:,bc:bc+8]; Gb=Gm[:,bc:bc+8]
            Hbb=H_reg[bc:bc+8,bc:bc+8]
            q_root=((R241@Hbb)*R241).sum(-1)
            dot=Gb@R241.T.float()
            vdot=Eb@R241.T.float()
            dJ_cand=q_root[None,:]-2.0*dot
            k_cand=kk_g[:,b:b+1].int()+KR[None,:].int()+vdot.round().int()
            kb=kk_g[:,b]
            mask_d=k_cand==(kb[:,None]-1)
            mask_u=k_cand==(kb[:,None]+1)
            dJd=torch.where(mask_d,dJ_cand,torch.full_like(dJ_cand,float('inf')))
            dJu=torch.where(mask_u,dJ_cand,torch.full_like(dJ_cand,float('inf')))
            bd=dJd.argmin(1); bu=dJu.argmin(1)
            dJ_down.append(dJd.gather(1,bd.unsqueeze(1)).squeeze(1))
            dJ_up.append(dJu.gather(1,bu.unsqueeze(1)).squeeze(1))
            d_down.append(R241[bd]); d_up.append(R241[bu])
        best_val=torch.full((M,),float('inf'),device=DEV); best_pair=torch.full((M,),-1,device=DEV,dtype=torch.int64)
        pair_list=[(d,r) for d in range(G) for r in range(G) if d!=r]
        for pi,(d,r) in enumerate(pair_list):
            bd_col=(gi*G+d)*8; br_col=(gi*G+r)*8
            Hcross=H_reg[bd_col:bd_col+8,br_col:br_col+8]
            cross=2.0*torch.einsum('mi,ij,mj->m',d_down[d],Hcross,d_up[r])
            tot_pair=dJ_down[d]+dJ_up[r]+cross
            kk_new=kk_g.clone(); kk_new[:,d]-=1; kk_new[:,r]+=1
            ssum=kk_new.sum(1)
            feas=(ssum<=16)|((ssum==17)&ALLOWED[kk_new[:,0].clamp(0,17),kk_new[:,1].clamp(0,17),kk_new[:,2].clamp(0,17)])
            tot_pair=torch.where(feas,tot_pair,torch.full_like(tot_pair,float('inf')))
            better=tot_pair<best_val
            best_val=torch.where(better,tot_pair,best_val)
            best_pair=torch.where(better,torch.full_like(best_pair,pi),best_pair)
        commit=(best_val<0)&boundary[:,gi]
        acc_groups+=int(commit.sum())
        if bool(commit.any()):
            dV=torch.zeros(M,G*8,device=DEV)
            for pi,(d,r) in enumerate(pair_list):
                sel=commit&(best_pair==pi)
                if bool(sel.any()):
                    dV[sel,d*8:(d+1)*8]+=d_down[d][sel]
                    dV[sel,r*8:(r+1)*8]+=d_up[r][sel]
                    kk[sel,gi*G+d]-=1; kk[sel,gi*G+r]+=1
            V[:,c0:c1]=V[:,c0:c1]+dV
            Gm-=dV@H_reg[c0:c1,:]
    J1=float(-((V-U_star)*Gm).sum())
    return V,kk,dict(sec=round(time.time()-t00,2),acc_frac=acc_groups/max(tot_groups,1),J_start=J0,J_end=J1,mono_ok=bool(J1<=J0+1e-9*max(1.0,abs(J0))))
