"""Step 0 profiler: 1 pass of exp78 240-root BCD on L1 gate/down, per-section CUDA-event timing."""
import sys,os,json,torch,time
sys.path[:0]=['../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
from diag73 import get_w, SRC, DEV
from diag75_step1 import load_grams
from packed76 import build_ctx76
from packed78 import iter0_cs_ldlq, _shrink_to_k, R241, KR
from e8lib77 import q_e8
def timed(fn,acc,key):
    s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
    s.record(); out=fn(); e.record(); torch.cuda.synchronize()
    acc[key]=acc.get(key,0.0)+s.elapsed_time(e); return out
for KEY in ['model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj']:
    Hc,He=load_grams(KEY); Whf=get_w(SRC,KEY).float(); M,N=Whf.shape
    C=S8.prepare_codebook(DEV); Cf=C.float(); crms=float(Cf.square().mean().sqrt())
    ctx=build_ctx76(Whf,Hc,Cf,blk=128,sinkhorn=True,dc_mode='off')
    su_eff=(ctx['su']*crms*1.0134*1.05).half().float()
    U=ctx['W_rot']/su_eff[:,None]
    H_it=ctx['H_rot']+0.5*ctx['dmean']*ctx['M_rms']
    V,kc,ovf,sec=iter0_cs_ldlq(U,H_it,4,16)
    nb=N//8; Gsz=4; Kmax=16
    group_k=kc.reshape(M,-1,Gsz).sum(-1).int()
    H_reg=ctx['H_rot']+0.6*ctx['dmean']*ctx['M_rms']
    invs=torch.linalg.inv(torch.stack([H_reg[b:b+8,b:b+8] for b in range(0,N,8)]))
    Gm=(U-V)@H_reg
    acc={}
    Vv=V.clone(); kk=kc.clone(); gk=group_k.clone()
    S=32
    for sb in range(0,nb,S):
        se=min(sb+S,nb); c0,c1=sb*8,se*8
        Gtile=timed(lambda: Gm[:,c0:c1].clone(),acc,'clone_Gtile')
        Dtile=torch.zeros_like(Gtile); Htile=H_reg[c0:c1,c0:c1]
        for jj in range(se-sb):
            bi=sb+jj; b=bi*8; g=bi//Gsz
            Eb=Vv[:,b:b+8]; Gb=Gtile[:,jj*8:jj*8+8]
            Hbb=H_reg[b:b+8,b:b+8]
            cstar=timed(lambda: Eb+Gb@invs[bi],acc,'c_star')
            k_budget=torch.clamp(Kmax-(gk[:,g]-kk[:,bi].int()).float(),max=9.0).clamp_min(0)
            v0=timed(lambda: _shrink_to_k(cstar,k_budget),acc,'q_e8_shrink')
            k_v0=((v0**2).sum(-1)/2.0).round()
            for _sh in range(3):
                bad=k_v0>k_budget
                if not bool(bad.any()): break
                n2=(cstar**2).sum(-1).clamp_min(1e-30)
                f=torch.where(bad,torch.sqrt((2.0*k_budget)/n2)*0.999,torch.ones_like(n2))
                f=torch.where(k_budget<=0,torch.zeros_like(f),f)
                cstar=cstar*f.unsqueeze(-1)
                v0=torch.where(bad.unsqueeze(-1),timed(lambda: _shrink_to_k(cstar,k_budget),acc,'q_e8_shrink'),v0)
                k_v0=((v0**2).sum(-1)/2.0).round()
            def gemm_mask():
                q_root=((R241@Hbb)*R241).sum(-1)
                a0=(v0-Eb)@Hbb-Gb
                dot_r=a0@R241.T
                delta_from_v0=q_root[None,:]+2.0*dot_r
                k_cand=k_v0[:,None].int()+KR[None,:].int()+(v0@R241.T).round().int()
                infeas=(k_cand>k_budget[:,None].int())|(k_cand>9)
                scores=torch.where(infeas,torch.full_like(delta_from_v0,float('inf')),delta_from_v0)
                return scores,k_cand
            scores,k_cand=timed(gemm_mask,acc,'gemm241_mask')
            def guard():
                best_r=scores.argmin(1)
                v_best=v0+R241[best_r]
                k_best=k_cand.gather(1,best_r.unsqueeze(1)).squeeze(1)
                dc=v_best-Eb
                dJ=-2.0*(dc*Gb).sum(-1)+((dc@Hbb)*dc).sum(-1)
                accm=(dJ<0)&(k_best<=k_budget.int())
                return best_r,v_best,k_best,dc,accm
            best_r,v_best,k_best,dc,accm=timed(guard,acc,'dJ_guard')
            if accm.any():
                k_old=kk[:,bi].clone()
                dch=torch.where(accm.view(-1,1),dc,torch.zeros_like(dc))
                Vv[:,b:b+8]=Vv[:,b:b+8]+dch; Dtile[:,jj*8:jj*8+8]=dch
                kk[:,bi]=torch.where(accm,k_best.to(torch.int16),kk[:,bi])
                gk[:,g]=gk[:,g]+torch.where(accm,k_best.int()-k_old.int(),torch.zeros_like(k_best))
                if jj<se-sb-1:
                    timed(lambda: dch@Htile[jj*8:jj*8+8,(jj+1)*8:],acc,'gtile_prep')  # placeholder timing below replaced
                    Gtile[:,(jj+1)*8:]-=dch@Htile[jj*8:jj*8+8,(jj+1)*8:]
        timed(lambda: Dtile@H_reg[c0:c1,:],acc,'flush_prep')
        Gm-=Dtile@H_reg[c0:c1,:]
    tot=sum(acc.values())
    print(KEY.split('layers.')[1],'M,N',M,N,'nb',nb,'total_ms',round(tot,1))
    for k,v in sorted(acc.items(),key=lambda x:-x[1]): print(f'  {k:16s} {v:8.1f} ms  {100*v/tot:.1f}%')
    print('  extrapolate x4 passes sec',round(tot*4/1000,2),flush=True)
