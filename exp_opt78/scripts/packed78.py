"""exp78 solver: unit-scale rotated-space (exp76 M1 layout) with V_e8 lattice values.
iter0: block-8 LDLQ along N with Conway-Sloane Q_E8 + group sphere projection.
BCD: 240-root algebraic GH-BCD (s=1, exact dJ guard, shell-budget masked), fixed RMS checkpoint."""
import sys,os,json,math,time,torch
sys.path[:0]=['../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from e8lib77 import q_e8, DEV
from cslq import quantize as CQ
from packed76 import decode_U76

def roots241():
    import itertools
    R=[]
    for i,j in itertools.combinations(range(8),2):
        for si in (1,-1):
            for sj in (1,-1):
                v=[0.0]*8; v[i]=float(si); v[j]=float(sj); R.append(v)
    for signs in itertools.product([0.5,-0.5],repeat=8):
        if sum(1 for s in signs if s<0)%2==0: R.append(list(signs))
    assert len(R)==240, len(R)
    R.append([0.0]*8)
    Rt=torch.tensor(R,dtype=torch.float32,device=DEV)
    assert torch.allclose((Rt**2).sum(1)[:240],torch.full((240,),2.0,device=DEV))
    return Rt
R241=roots241()
KR=torch.cat([torch.ones(240,device=DEV),torch.zeros(1,device=DEV)])

@torch.no_grad()
def _shrink_to_k(t,k_budget):
    """t [M,8] targets -> v=q_e8(t) with per-row k(v)<=k_budget (radial shrink iterations)."""
    v=q_e8(t)
    for _ in range(20):
        kn=(v**2).sum(-1)/2.0
        bad=kn>k_budget.float()
        if not bool(bad.any()): break
        f=torch.where(bad,torch.sqrt((k_budget.float()/kn.clamp_min(1e-30)))*0.999,torch.ones_like(kn))
        f=torch.where(k_budget<=0,torch.zeros_like(f),f)
        t=t*f.unsqueeze(-1)
        v=q_e8(t)
    return v

@torch.no_grad()
def iter0_cs_ldlq(U_star,H_it,G,Kmax):
    """Block-8 LDLQ along axis1 with Q_E8 + group sphere projection. Returns V, k_cur [M,nb], overflow_frac, sec."""
    t00=time.time()
    M,N=U_star.shape; nb=N//8; ng=nb//G
    L=CQ.block_ldl(H_it,8)
    V=torch.zeros_like(U_star); k_cur=torch.zeros((M,nb),dtype=torch.int16,device=DEV)
    overflow=0; tot_groups=0
    for g in range(ng-1,-1,-1):
        b0=g*G; b1=(g+1)*G
        targets=[]
        for b in range(b1-1,b0-1,-1):
            sl=slice(b*8,(b+1)*8)
            t=U_star[:,sl].clone()
            if (b+1)<nb:
                err=U_star[:,(b+1)*8:]-V[:,(b+1)*8:]
                t=t+err@L[(b+1)*8:,b*8:(b+1)*8]
            targets.append(t)  # reverse order within group
        targets=torch.stack(targets,dim=1)  # [M,G,8] reversed block order
        Vs=[]
        for gi in range(G):
            Vs.append(_shrink_to_k(targets[:,gi,:],torch.full((M,),9.0,device=DEV)))
        Vs=torch.stack(Vs,dim=1)  # reversed order
        # sphere projection on group (cumulative radial shrink on targets)
        cum=torch.ones(M,device=DEV)
        for _ in range(20):
            ks=(Vs**2).sum(-1)/2.0
            gsum=ks.sum(1)
            bad=gsum>Kmax
            if not bool(bad.any()): break
            if _==0:
                overflow+=int(bad.sum()); tot_groups+=M
            rho=torch.sqrt(torch.clamp(2.0*Kmax/((Vs**2).sum(dim=(-1,-2))).clamp_min(1e-30),max=1.0))*0.999
            if _>0: rho=rho*0.96
            cum=torch.where(bad,cum*rho,cum)
            tgt=targets*cum.view(-1,1,1)
            Vs2=[]
            for gi in range(G): Vs2.append(_shrink_to_k(tgt[:,gi,:],torch.full((M,),9.0,device=DEV)))
            Vs=torch.stack(Vs2,dim=1)
        # un-reverse into V
        for gi in range(G):
            b=b1-1-gi
            V[:,b*8:(b+1)*8]=Vs[:,gi,:]
            k_cur[:,b]=(((Vs[:,gi,:]**2).sum(-1)/2.0).round()).to(torch.int16)
    return V,k_cur,(overflow/max(tot_groups,1)),round(time.time()-t00,2)

@torch.no_grad()
def bcd_v78(U_star,W_rot,H_rot,M_rms,dmean,ivf_unused,idx_dummy,V0,k_cur0,su_eff,sv,Dc,din,dout,W_hf,blk,G,Kmax,
            gammas=(0.60,0.30,0.15,0.08),P=4,rms_limit=0.335,S=32):
    """240-root algebraic GH-BCD. V0 lattice matrix [M,N]; returns V, k_cur, hist, trig, sec."""
    t00=time.time()
    M,N=U_star.shape; nb=N//8; ng=nb//G
    V=V0.clone(); k_cur=k_cur0.clone()
    group_k=k_cur.reshape(M,ng,G).sum(-1).to(torch.int32)
    Wnorm=float(W_hf.float().square().mean().sqrt()); W_hfG=W_hf.float().to(DEV)
    def rms_now(Vv):
        Wh=decode_U76(Vv,su_eff,sv,Dc,din,dout,blk)
        r=float(((Wh-W_hfG)**2).mean().sqrt()/Wnorm); del Wh; return r
    def run_pass(gamma,idx_in_V):
        H_reg=H_rot+gamma*dmean*M_rms
        invs=torch.linalg.inv(torch.stack([H_reg[b:b+8,b:b+8] for b in range(0,N,8)]))
        Gm=(U_star-idx_in_V)@H_reg
        J0=float(-((idx_in_V-U_star)*Gm).sum())
        Vv=idx_in_V.clone(); kk=k_cur.clone(); gk=group_k.clone(); acc_tot=0
        for sb in range(0,nb,S):
            se=min(sb+S,nb); c0,c1=sb*8,se*8
            Gtile=Gm[:,c0:c1].clone(); Dtile=torch.zeros_like(Gtile); Htile=H_reg[c0:c1,c0:c1]
            for jj in range(se-sb):
                bi=sb+jj; b=bi*8; g=bi//G
                Eb=Vv[:,b:b+8]; Gb=Gtile[:,jj*8:jj*8+8]
                Hbb=H_reg[b:b+8,b:b+8]
                cstar=Eb+Gb@invs[bi]
                k_budget=torch.clamp(Kmax-(gk[:,g]-kk[:,bi].int()).float(),max=9.0).clamp_min(0)
                v0=_shrink_to_k(cstar,k_budget)
                k_v0=((v0**2).sum(-1)/2.0).round()
                # shrink rows still over budget (re-decode scaled cstar)
                for _sh in range(3):
                    bad=k_v0>k_budget
                    if not bool(bad.any()): break
                    n2=(cstar**2).sum(-1).clamp_min(1e-30)
                    f=torch.where(bad,torch.sqrt((2.0*k_budget)/n2)*0.999,torch.ones_like(n2))
                    f=torch.where(k_budget<=0,torch.zeros_like(f),f)
                    cstar=cstar*f.unsqueeze(-1)
                    v0=torch.where(bad.unsqueeze(-1),_shrink_to_k(cstar,k_budget),v0)
                    k_v0=((v0**2).sum(-1)/2.0).round()
                q_root=((R241@Hbb)*R241).sum(-1)
                a0=(v0-Eb)@Hbb-Gb
                dot_r=a0@R241.T
                delta_from_v0=q_root[None,:]+2.0*dot_r
                k_cand=k_v0[:,None].int()+KR[None,:].int()+(v0@R241.T).round().int()
                infeas=(k_cand>k_budget[:,None].int())|(k_cand>9)
                scores=torch.where(infeas,torch.full_like(delta_from_v0,float('inf')),delta_from_v0)
                best_r=scores.argmin(1)
                v_best=v0+R241[best_r]
                k_best=k_cand.gather(1,best_r.unsqueeze(1)).squeeze(1)
                dc=v_best-Eb
                dJ=-2.0*(dc*Gb).sum(-1)+((dc@Hbb)*dc).sum(-1)
                acc=(dJ<0)&(k_best<=k_budget.int())
                acc_tot+=int(acc.sum())
                dch=torch.where(acc.view(-1,1),dc,torch.zeros_like(dc))
                if acc.any():
                    k_old=kk[:,bi].clone()
                    Vv[:,b:b+8]=Vv[:,b:b+8]+dch; Dtile[:,jj*8:jj*8+8]=dch
                    kk[:,bi]=torch.where(acc,k_best.to(torch.int16),kk[:,bi])
                    gk[:,g]=gk[:,g]+torch.where(acc,k_best.int()-k_old.int(),torch.zeros_like(k_best))
                if jj<se-sb-1:
                    Gtile[:,(jj+1)*8:]-=dch@Htile[jj*8:jj*8+8,(jj+1)*8:]
            Gm-=Dtile@H_reg[c0:c1,:]
        J1=float(-((Vv-U_star)*Gm).sum())
        return Vv,kk,gk,dict(J_start=J0,J_end=J1,mono_ok=bool(J1<=J0+1e-9*max(1.0,abs(J0))),acc_frac=acc_tot/(M*nb),rms_after=rms_now(Vv),gamma=gamma)
    hist=[]; trig={'revert':0,'fallback':0}
    gam=list(gammas)
    for ps in range(P):
        prev_rms=rms_now(V)
        V_new,kk_new,gk_new,rec=run_pass(gam[min(ps,len(gam)-1)],V)
        rec['pass_']=ps; rec['prev_rms']=prev_rms
        accept=(rec['rms_after']<=max(rms_limit,prev_rms)) and rec['mono_ok']
        rec['accepted']=bool(accept); hist.append(rec)
        if accept:
            V,k_cur,group_k=V_new,kk_new,gk_new; continue
        trig['revert']+=1; rec['reverted']=True
        trig['fallback']+=1
        Vf,kkf,gkf,recf=run_pass(gam[min(ps,len(gam)-1)]*1.5,V)
        recf['pass_']=ps; recf['fallback']=True; recf['prev_rms']=prev_rms
        recf['accepted']=bool((recf['rms_after']<=max(rms_limit,prev_rms)) and recf['mono_ok'])
        hist.append(recf)
        if recf['accepted']: V,k_cur,group_k=Vf,kkf,gkf
        break
    return V,k_cur,hist,trig,round(time.time()-t00,2)
