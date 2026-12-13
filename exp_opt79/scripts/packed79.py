"""exp79 solver: lean Conway-Sloane, Init A (block-32 LDLQ + polish), Init B (group-consistent 8x8 LDLQ
with bisection redo), fast 240-root GH-BCD (fused fp16 GEMM, <=2 Q_E8 calls/block, local-skip pass)."""
import sys,os,json,math,time,torch
sys.path[:0]=['../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from e8lib77 import q_e8 as q_e8_ref, DEV
from packed78 import R241, KR
R241H=R241.half()
from packed76 import decode_U76
from cslq import quantize as CQ

@torch.no_grad()
def q_e8_fast(x):
    """Lean Conway-Sloane E8 decoder (no sync, no clone): identical outputs to e8lib77.q_e8."""
    def qd8(v):
        a=torch.round(v)
        s=a.sum(-1,keepdim=True)
        frac=(v-a).abs()
        i=frac.argmax(-1,keepdim=True)
        ai=a.gather(-1,i); xi=v.gather(-1,i)
        step=torch.where(xi>=ai,torch.ones_like(ai),-torch.ones_like(ai))
        delta=torch.zeros_like(a).scatter(-1,i,step*(s%2!=0).to(v.dtype))
        return a+delta
    c1=qd8(x); c2=qd8(x-0.5)+0.5
    d1=((x-c1)**2).sum(-1); d2=((x-c2)**2).sum(-1)
    return torch.where((d1<=d2).unsqueeze(-1),c1,c2)

@torch.no_grad()
def shrink2(t,k_budget):
    """v=q_e8(t); one radial shrink iteration for rows with k(v)>k_budget. Returns v."""
    v=q_e8_fast(t)
    kn=((v**2).sum(-1)/2.0)
    bad=kn>k_budget
    if bool(bad.any()):
        f=torch.where(bad,torch.sqrt(torch.clamp(k_budget/kn.clamp_min(1e-30),max=1.0))*0.999,torch.ones_like(kn))
        f=torch.where(k_budget<=0,torch.zeros_like(f),f)
        v=torch.where(bad.unsqueeze(-1),q_e8_fast(t*f.unsqueeze(-1)),v)
    return v

@torch.no_grad()
def bisect_decode79(t,Kmax):
    """t [M,G,8] group targets (lattice units). Largest rho in (0,1] (8-step bisection) with sum k<=Kmax.
    Returns v [M,G,8], rho [M]."""
    M=t.shape[0]
    lo=torch.zeros(M,device=DEV); hi=torch.ones(M,device=DEV)
    for _ in range(8):
        mid=(lo+hi)/2
        v=q_e8_fast(t*mid.view(-1,1,1))
        feas=((v**2).sum(-1)/2.0).sum(-1)<=Kmax
        lo=torch.where(feas,mid,lo); hi=torch.where(feas,hi,mid)
    return q_e8_fast(t*lo.view(-1,1,1)),lo

@torch.no_grad()
def _score240(Eb,Gb,Hbb,v0,k_v0,k_budget):
    """Exact 240-root candidate scoring. Returns v_best,k_best,dJ_best."""
    a0=(v0-Eb)@Hbb-Gb
    dot2=torch.matmul(torch.stack([a0,v0]).half(),R241H.T).float()  # [2,M,241] single batched GEMM
    dot_r=dot2[0]; v0dot=dot2[1]
    q_root=((R241@Hbb)*R241).sum(-1)
    delta_from_v0=q_root[None,:]+2.0*dot_r
    k_cand=k_v0[:,None].int()+KR[None,:].int()+v0dot.round().int()
    infeas=k_cand>k_budget[:,None].int()
    scores=torch.where(infeas,torch.full_like(delta_from_v0,float('inf')),delta_from_v0)
    best_r=scores.argmin(1)
    v_best=v0+R241[best_r]
    k_best=k_cand.gather(1,best_r.unsqueeze(1)).squeeze(1)
    dc=v_best-Eb
    dJ=-2.0*(dc*Gb).sum(-1)+((dc@Hbb)*dc).sum(-1)
    return v_best,k_best,dJ

@torch.no_grad()
def iter0_initA(U_star,H_it,G,Kmax,polish_passes=1):
    """Block-(8G) LDLQ (reverse) + bisection group decode + intra-group 240-root polish."""
    t00=time.time()
    M,N=U_star.shape; B=8*G; nb=N//8; ng=N//B
    L=CQ.block_ldl(H_it,B)
    V=torch.zeros_like(U_star); k_cur=torch.zeros((M,nb),dtype=torch.int16,device=DEV)
    overflow_rows=0
    for g in range(ng-1,-1,-1):
        sl=slice(g*B,(g+1)*B)
        t=U_star[:,sl].clone()
        if g+1<ng:
            err=U_star[:,(g+1)*B:]-V[:,(g+1)*B:]
            t=t+err@L[(g+1)*B:,g*B:(g+1)*B]
        tg=t.reshape(M,G,8)
        vg,rho=bisect_decode79(tg,Kmax)
        overflow_rows+=int((rho<0.999).sum())
        # intra-group polish under H_gg metric
        H_gg=H_it[sl,sl]
        invs=[torch.linalg.inv(H_gg[b*8:(b+1)*8,b*8:(b+1)*8]) for b in range(G)]
        vg=vg.clone()
        for _pp in range(polish_passes):
            Gg=(tg.reshape(M,B)-vg.reshape(M,B))@H_gg
            for b in range(G):
                Eb=vg[:,b,:].clone(); Gb=Gg[:,b*8:(b+1)*8].clone()
                Hbb=H_gg[b*8:(b+1)*8,b*8:(b+1)*8]
                cstar=Eb+Gb@invs[b]
                ks_cur=((vg**2).sum(-1)/2.0); gk=ks_cur.sum(1)
                k_budget=torch.clamp(Kmax-(gk-ks_cur[:,b]),max=float(Kmax)).clamp_min(0)
                v0=shrink2(cstar,k_budget)
                k_v0=((v0**2).sum(-1)/2.0).round()
                v_best,k_best,dJ=_score240(Eb,Gb,Hbb,v0,k_v0,k_budget)
                acc=(dJ<0)&(k_best<=k_budget.int())
                if acc.any():
                    dc=torch.where(acc.view(-1,1),v_best-Eb,torch.zeros_like(Eb))
                    vg[:,b,:]=Eb+dc
                    Gg=Gg-dc@H_gg[b*8:(b+1)*8,:]
        V[:,sl]=vg.reshape(M,B)
        k_cur[:,g*G:(g+1)*G]=(((vg**2).sum(-1)/2.0).round()).to(torch.int16)
    return V,k_cur,overflow_rows/(M*ng),round(time.time()-t00,2)

@torch.no_grad()
def iter0_initB(U_star,H_it,G,Kmax):
    """Group-consistent 8x8 LDLQ: external feedback targets, intra-group LDLQ, bisection redo on overflow."""
    t00=time.time()
    M,N=U_star.shape; nb=N//8; ng=nb//G
    L=CQ.block_ldl(H_it,8)
    V=torch.zeros_like(U_star); k_cur=torch.zeros((M,nb),dtype=torch.int16,device=DEV)
    overflow_rows=0
    def run_group(t_ext,rho):
        """t_ext [M,G,8] external-feedback targets (unscaled). rho [M] scale. Returns Vg [M,G,8] (reversed-block order applied internally)."""
        Vg=torch.zeros_like(t_ext)
        for gi in range(G-1,-1,-1):
            b_rel=gi
            t=t_ext[:,gi,:]*rho.view(-1,1)
            if gi+1<G:
                err=t_ext[:,gi+1:,:]*rho.view(-1,1,1)-Vg[:,gi+1:,:]
                # feedback from later blocks inside group via global L sub-blocks: err [M,(G-1-gi)*8] @ L[blockcols, bcols]
                bcol=slice((gi)*8,(gi+1)*8)
                later=slice((gi+1)*8,G*8)
                t=t+err.reshape(M,-1)@L[later,bcol] if False else t+err.reshape(M,-1)@L[(gi+1)*8:G*8,gi*8:(gi+1)*8]
                # NOTE: L here is global [N,N]; group offset handled by caller via t_ext already including external fb; intra-group uses global L blocks relative group start -- fixed below by caller slicing. (placeholder replaced in actual loop)
            Vg[:,gi,:]=q_e8_fast(t)
        return Vg
    # NOTE: run_group above is replaced by inline implementation below (global L offsets handled explicitly)
    for g in range(ng-1,-1,-1):
        b0=g*G; b1=(g+1)*G; c0=b0*8; c1=b1*8
        # external targets: U + feedback from cols >= c1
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
        ks=((Vg**2).sum(-1)/2.0); gsum=ks.sum(1)
        overflow_rows+=int((gsum>Kmax).sum())
        if bool((gsum>Kmax).any()):
            lo=torch.zeros(M,device=DEV); hi=torch.ones(M,device=DEV)
            # rows already feasible keep rho=1: bisect only via lo/hi init (feasible rows: lo stays... init lo=0,hi=1; feasible at mid=0.5 sets lo=0.5... loses rho=1. Fix: feasible rows pinned rho=1.
            feas0=gsum<=Kmax
            lo=torch.where(feas0,torch.ones(M,device=DEV),lo); hi=torch.where(feas0,torch.ones(M,device=DEV),hi)
            for _ in range(8):
                mid=(lo+hi)/2
                Vg2=run_intra(mid)
                feas=((Vg2**2).sum(-1)/2.0).sum(1)<=Kmax
                lo=torch.where(feas,mid,lo); hi=torch.where(feas,hi,mid)
            rho=lo; Vg=run_intra(rho)
        V[:,c0:c1]=Vg.reshape(M,G*8)
        k_cur[:,b0:b1]=(((Vg**2).sum(-1)/2.0).round()).to(torch.int16)
    return V,k_cur,overflow_rows/(M*ng),round(time.time()-t00,2)

@torch.no_grad()
def bcd_v79(U_star,W_rot,H_rot,M_rms,dmean,V0,k_cur0,su_eff,sv,Dc,din,dout,W_hf,blk,G,Kmax,
            gammas=(0.50,0.20,0.08),P=3,local_last=False,rms_limit=0.335,S=32):
    """Fast 240-root GH-BCD: fused fp16 GEMM, <=2 Q_E8 evals/block, local-skip last pass option."""
    t00=time.time()
    M,N=U_star.shape; nb=N//8; ng=nb//G
    V=V0.clone(); k_cur=k_cur0.clone()
    group_k=k_cur.reshape(M,ng,G).sum(-1).to(torch.int32)
    Wnorm=float(W_hf.float().square().mean().sqrt()); W_hfG=W_hf.float().to(DEV)
    Rh=R241.half()
    def rms_now(Vv):
        Wh=decode_U76(Vv,su_eff,sv,Dc,din,dout,blk)
        r=float(((Wh-W_hfG)**2).mean().sqrt()/Wnorm); del Wh; return r
    def run_pass(gamma,local,V_in,k_in,gk_in):
        H_reg=H_rot+gamma*dmean*M_rms
        invs=torch.linalg.inv(torch.stack([H_reg[b:b+8,b:b+8] for b in range(0,N,8)]))
        Gm=(U_star-V_in)@H_reg
        J0=float(-((V_in-U_star)*Gm).sum())
        Vv=V_in.clone(); kk=k_in.clone(); gk=gk_in.clone(); acc_tot=0
        for sb in range(0,nb,S):
            se=min(sb+S,nb); c0,c1=sb*8,se*8
            Gtile=Gm[:,c0:c1].clone(); Dtile=torch.zeros_like(Gtile); Htile=H_reg[c0:c1,c0:c1]
            for jj in range(se-sb):
                bi=sb+jj; b=bi*8; g=bi//G
                Eb=Vv[:,b:b+8]; Gb=Gtile[:,jj*8:jj*8+8]
                Hbb=H_reg[b:b+8,b:b+8]
                k_budget=torch.clamp(Kmax-(gk[:,g]-kk[:,bi].int()).float(),max=float(Kmax)).clamp_min(0)
                if local:
                    v0=Eb; k_v0=kk[:,bi].float()
                else:
                    cstar=Eb+Gb@invs[bi]
                    v0=shrink2(cstar,k_budget)
                    k_v0=((v0**2).sum(-1)/2.0).round()
                v_best,k_best,dJ=_score240(Eb,Gb,Hbb,v0,k_v0,k_budget)
                acc=(dJ<0)&(k_best<=k_budget.int())
                acc_tot+=int(acc.sum())
                dch=torch.where(acc.view(-1,1),v_best-Eb,torch.zeros_like(Eb))
                if acc.any():
                    k_old=kk[:,bi].clone()
                    Vv[:,b:b+8]=Vv[:,b:b+8]+dch; Dtile[:,jj*8:jj*8+8]=dch
                    kk[:,bi]=torch.where(acc,k_best.to(torch.int16),kk[:,bi])
                    gk[:,g]=gk[:,g]+torch.where(acc,k_best.int()-k_old.int(),torch.zeros_like(k_best))
                if jj<se-sb-1:
                    Gtile[:,(jj+1)*8:]-=dch@Htile[jj*8:jj*8+8,(jj+1)*8:]
            Gm-=Dtile@H_reg[c0:c1,:]
        J1=float(-((Vv-U_star)*Gm).sum())
        return Vv,kk,gk,dict(J_start=J0,J_end=J1,mono_ok=bool(J1<=J0+1e-9*max(1.0,abs(J0))),acc_frac=acc_tot/(M*nb),rms_after=rms_now(Vv),gamma=gamma,local=bool(local))
    hist=[]; trig={'revert':0,'fallback':0}
    gam=list(gammas)
    for ps in range(P):
        prev_rms=rms_now(V)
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
    return V,k_cur,hist,trig,round(time.time()-t00,2)
