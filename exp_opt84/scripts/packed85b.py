"""exp80 solver: InitB with K17_sub feasibility + branchless fast 240-root BCD (h_scale lam)."""
import sys,os,json,math,time,torch
sys.path[:0]=['../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from e8lib77 import DEV
from packed79 import q_e8_fast, R241, KR, R241H
from packed85 import decode_U85
from packed84 import _score240_84
from cslq import quantize as CQ

@torch.no_grad()
def shrink_branchless(cstar,Eb,k_budget):
    """Spec branchless shrink: q_e8, then 2 fixed masked radial steps (0.98, 0.94), fallback to Eb. No syncs."""
    v=q_e8_fast(cstar)
    cs=cstar
    for f0 in (0.98,0.94):
        kn=((v**2).sum(-1)/2.0)
        over=kn>k_budget
        n2=(cs**2).sum(-1).clamp_min(1e-8)
        sc=torch.where(over,torch.sqrt((2.0*k_budget.clamp_min(0))/n2)*f0,torch.ones_like(n2))
        cs=cs*sc.unsqueeze(-1)
        v=torch.where(over.unsqueeze(-1),q_e8_fast(cs),v)
    kn=((v**2).sum(-1)/2.0)
    v=torch.where((kn>k_budget).unsqueeze(-1),Eb,v)
    return v

@torch.no_grad()
def _score240_80(Eb,Gb,Hbb,v0,k_v0,kk_group,b,k_budget,ALLOWED):
    """Fused fp16 GEMM scoring with K17_sub feasibility mask. kk_group [M,4] current shells."""
    a0=(v0-Eb)@Hbb-Gb
    dot2=torch.matmul(torch.stack([a0,v0]).half(),R241H.T).float()
    dot_r=dot2[0]; v0dot=dot2[1]
    q_root=((R241@Hbb)*R241).sum(-1)
    delta_from_v0=q_root[None,:]+2.0*dot_r
    k_cand=k_v0[:,None].int()+KR[None,:].int()+v0dot.round().int()
    s_oth=(kk_group.sum(1,keepdim=True)-kk_group[:,b:b+1]).int()
    tot=s_oth+k_cand
    idxs=[]
    for j in range(4):
        idxs.append(k_cand if j==b else kk_group[:,j].unsqueeze(1).expand(-1,241))
    feas=(tot<=16)|((tot==17)&ALLOWED[idxs[0].clamp(0,17),idxs[1].clamp(0,17),idxs[2].clamp(0,17)])
    scores=torch.where(feas,delta_from_v0,torch.full_like(delta_from_v0,float('inf')))
    best_r=scores.argmin(1)
    v_best=v0+R241[best_r]
    k_best=k_cand.gather(1,best_r.unsqueeze(1)).squeeze(1)
    dc=v_best-Eb
    dJ=-2.0*(dc*Gb).sum(-1)+((dc@Hbb)*dc).sum(-1)
    # exact feasibility recomputation (fp16 dot rounding guard)
    k_exact=((v_best**2).sum(-1)/2.0).round().long()
    kk_tup=kk_group.clone(); kk_tup[:,b]=k_exact
    tot_exact=kk_tup.sum(1)
    feas_exact=(tot_exact<=16)|((tot_exact==17)&ALLOWED[kk_tup[:,0].clamp(0,17),kk_tup[:,1].clamp(0,17),kk_tup[:,2].clamp(0,17)])
    dJ=torch.where(feas_exact,dJ,torch.full_like(dJ,float('inf')))
    return v_best,k_exact,dJ

@torch.no_grad()
def iter0_initB80(U_star,H_it,G,ALLOWED):
    """Group-consistent 8x8 LDLQ with K17_sub feasibility bisection redo. Kmax=17."""
    t00=time.time()
    M,N=U_star.shape; nb=N//8; ng=nb//G; Kmax=17
    L=CQ.block_ldl(H_it,8)
    V=torch.zeros_like(U_star); k_cur=torch.zeros((M,nb),dtype=torch.int16,device=DEV)
    overflow_rows=0
    def group_feas(Vg):
        kn=((Vg**2).sum(-1)/2.0).round().long()
        s=kn.sum(1)
        allowed=ALLOWED[kn[:,0].clamp(0,17),kn[:,1].clamp(0,17),kn[:,2].clamp(0,17)]&(kn[:,3]>=0)
        return (s<=16)|((s==17)&allowed)
    for g in range(ng-1,-1,-1):
        b0=g*G; b1=(g+1)*G; c0=b0*8; c1=b1*8
        t_ext=torch.zeros(M,G,8,device=DEV)
        for gi in range(G):
            b=b0+gi; sl=slice(b*8,(b+1)*8)
            t=U_star[:,sl].clone()
            if c1<N:
                err=U_star[:,c1:]-V[:,c1:]
                t=t+err@L[c1:,b*8:(b+1)*8]
            t_ext[:,gi,:]=t
        def run_intra(rho):
            Vg=torch.zeros(M,G,8,device=DEV)
            for gi in range(G-1,-1,-1):
                b=b0+gi
                t=t_ext[:,gi,:]*rho.view(-1,1)
                if gi+1<G:
                    err=(t_ext[:,gi+1:,:]*rho.view(-1,1,1)-Vg[:,gi+1:,:]).reshape(M,-1)
                    t=t+err@L[(b+1)*8:c1,b*8:(b+1)*8]
                Vg[:,gi,:]=q_e8_fast(t)
            return Vg
        rho=torch.ones(M,device=DEV)
        Vg=run_intra(rho)
        feas=group_feas(Vg)
        overflow_rows+=int((~feas).sum())
        if not bool(feas.all()):
            lo=torch.zeros(M,device=DEV); hi=torch.ones(M,device=DEV)
            lo=torch.where(feas,torch.ones(M,device=DEV),lo); hi=torch.where(feas,torch.ones(M,device=DEV),hi)
            for _ in range(8):
                mid=(lo+hi)/2
                Vg2=run_intra(mid)
                f2=group_feas(Vg2)
                lo=torch.where(f2,mid,lo); hi=torch.where(f2,hi,mid)
            Vg=run_intra(lo)
        V[:,c0:c1]=Vg.reshape(M,G*8)
        k_cur[:,b0:b1]=(((Vg**2).sum(-1)/2.0).round()).to(torch.int16)
    return V,k_cur,overflow_rows/(M*ng),round(time.time()-t00,2)

@torch.no_grad()
def bcd_v85(U_star,W_rot,H_rot,M_rms,h_scale,V0,k_cur0,su_eff,sv,Dc,din,dout,W_hf,blk,G,ALLOWED,Kmax=17,
            gammas=(0.45,0.20,0.08,0.03),P=4,local_last=True,rms_limit=0.335,S=32,profile=False,proactive=True,blk_out=128):
    """Branchless fast 240-root GH-BCD with K17_sub mask + h_scale lam + fixed RMS checkpoint."""
    t00=time.time()
    M,N=U_star.shape; nb=N//8; ng=nb//G
    V=V0.clone(); k_cur=k_cur0.clone()
    group_k=k_cur.reshape(M,ng,G).sum(-1).to(torch.int32)
    Wnorm=float(W_hf.float().square().mean().sqrt()); W_hfG=W_hf.float().to(DEV)
    prof={}
    def _timed(key,fn):
        s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
        s.record(); out=fn(); e.record(); e.synchronize()
        prof[key]=prof.get(key,0.0)+s.elapsed_time(e); return out
    def rms_now(Vv):
        Wh=decode_U85(Vv,su_eff,sv,Dc,din,dout,blk,blk_out)
        r=float(((Wh-W_hfG)**2).mean().sqrt()/Wnorm); del Wh; return r
    def run_pass(gamma,local,V_in,k_in,gk_in):
        H_reg=H_rot+gamma*h_scale*M_rms
        invs=torch.linalg.inv(torch.stack([H_reg[b:b+8,b:b+8] for b in range(0,N,8)]))
        Gm=(U_star-V_in)@H_reg
        J0=float(-((V_in-U_star)*Gm).sum())
        Vv=V_in.clone(); kk=k_in.clone(); gk=gk_in.clone(); acc_tot=torch.zeros((),device=DEV)
        for sb in range(0,nb,S):
            se=min(sb+S,nb); c0,c1=sb*8,se*8
            Gtile=Gm[:,c0:c1].clone(); Dtile=torch.zeros_like(Gtile); Htile=H_reg[c0:c1,c0:c1]
            if not local:
                Eb_all=Vv[:,c0:c1].reshape(M,se-sb,8)
                Gb_all0=Gtile.reshape(M,se-sb,8)
                invs_sb=invs[sb:se]
                cstar_all=Eb_all+torch.einsum('msi,sij->msj',Gb_all0,invs_sb)
                gidx=torch.arange(sb,se,device=DEV)//G
                kbud_all=torch.clamp(Kmax-(gk[:,gidx]-kk[:,sb:se].int()).float(),max=float(Kmax)).clamp_min(0)
                if profile:
                    v0_all=_timed('qe8_shrink',lambda: shrink_branchless(cstar_all.reshape(-1,8),Eb_all.reshape(-1,8),kbud_all.reshape(-1))).reshape(M,se-sb,8)
                else:
                    v0_all=shrink_branchless(cstar_all.reshape(-1,8),Eb_all.reshape(-1,8),kbud_all.reshape(-1)).reshape(M,se-sb,8)
            for jj in range(se-sb):
                bi=sb+jj; b=bi*8; g=bi//G
                Eb=Vv[:,b:b+8].clone(); Gb=Gtile[:,jj*8:jj*8+8].clone()
                Hbb=H_reg[b:b+8,b:b+8]
                kk_group=kk[:,g*G:(g+1)*G].int()
                k_budget=torch.clamp(Kmax-(gk[:,g]-kk[:,bi].int()).float(),max=float(Kmax)).clamp_min(0)
                if local:
                    v0=Eb; k_v0=kk[:,bi].float()
                else:
                    v0=v0_all[:,jj,:]
                    k_v0=((v0**2).sum(-1)/2.0).round()
                if profile:
                    v_best,k_best,dJ=_timed('gemm_mask',lambda: _score240_84(Eb,Gb,Hbb,v0,k_v0,kk_group,bi-g*G,k_budget,Kmax,ALLOWED))
                else:
                    v_best,k_best,dJ=_score240_84(Eb,Gb,Hbb,v0,k_v0,kk_group,bi-g*G,k_budget,Kmax,ALLOWED)
                acc=(dJ<0)
                acc_tot=acc_tot+acc.sum()
                dch=torch.where(acc.view(-1,1),v_best-Eb,torch.zeros_like(Eb))
                k_old=kk[:,bi].clone()
                Vv[:,b:b+8]=Vv[:,b:b+8]+dch; Dtile[:,jj*8:jj*8+8]=dch
                kk[:,bi]=torch.where(acc,k_best.to(torch.int16),kk[:,bi])
                gk[:,g]=gk[:,g]+torch.where(acc,k_best.int()-k_old.int(),torch.zeros_like(k_best))
                if jj<se-sb-1:
                    Gtile[:,(jj+1)*8:]-=dch@Htile[jj*8:jj*8+8,(jj+1)*8:]
            Gm-=Dtile@H_reg[c0:c1,:]
        J1=float(-((Vv-U_star)*Gm).sum())
        return Vv,kk,gk,dict(J_start=J0,J_end=J1,mono_ok=bool(J1<=J0+1e-9*max(1.0,abs(J0))),acc_frac=float(acc_tot)/(M*nb),rms_after=rms_now(Vv),gamma=gamma,local=bool(local))
    hist=[]; trig={'revert':0,'fallback':0}
    gam=list(gammas)
    for ps in range(P):
        prev_rms=rms_now(V)
        if proactive and P>=4:
            if ps==2 and prev_rms>rms_limit-0.01:
                gam[2]=max(gam[2],0.14)
                if len(gam)>3: gam[3]=max(gam[3],0.08)
            if ps==3 and prev_rms>rms_limit-0.004:
                gam[3]=max(gam[3],0.15)
        local=bool(local_last and ps==P-1)
        V_new,kk_new,gk_new,rec=run_pass(gam[min(ps,len(gam)-1)],local,V,k_cur,group_k)
        rec['pass_']=ps; rec['prev_rms']=prev_rms
        accept=(rec['rms_after']<=max(rms_limit,prev_rms)) and rec['mono_ok']
        rec['accepted']=bool(accept); hist.append(rec)
        if accept:
            V,k_cur,group_k=V_new,kk_new,gk_new; continue
        trig['revert']+=1; rec['reverted']=True
        trig['fallback']+=1
        Vf,kkf,gkf,recf=run_pass(gam[min(ps,len(gam)-1)]*1.5,True,V,k_cur,group_k)
        recf['pass_']=ps; recf['fallback']=True; recf['prev_rms']=prev_rms
        recf['accepted']=bool((recf['rms_after']<=max(rms_limit,prev_rms)) and recf['mono_ok'])
        hist.append(recf)
        if recf['accepted']: V,k_cur,group_k=Vf,kkf,gkf
        break
    return V,k_cur,hist,trig,round(time.time()-t00,2),prof
