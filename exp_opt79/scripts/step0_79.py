"""exp79 Step 0: G_test ablation ladder L0-L3 (Sphere4) + Sphere8 rungs; isolating exp78 vs exp77 gap."""
import sys,os,json,math,time,torch
sys.path[:0]=['../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from e8lib77 import q_e8, DEV
from sphere78 import shell_clip_encode78, dp_tables, load_lut
from pathlib import Path
RES=Path('../exp_opt79/results')
def metrics(G,Q):
    err=(G-Q).float(); den=float((G.float()**2).sum()); mse=float((err**2).sum())
    return dict(sqnr=round(-10*math.log10(max(mse/den,1e-30)),3),rms_pct=round(100*math.sqrt(mse/den),3))
def fit_beta(X,Q):
    Qf=Q.float(); return float((X.float()*Qf).sum()/max(float((Qf*Qf).sum()),1e-30))
@torch.no_grad()
def bisect_clip(Xg,Delta,Kmax,kmax,steps=8):
    """Xg [...,B,8]. Largest rho in (0,1] (8-step bisection) with sum k<=Kmax and k_m<=kmax. Returns v, overflow_frac(0 by construction)."""
    shp=Xg.shape[:-2]
    lo=torch.zeros(shp,device=DEV); hi=torch.ones(shp,device=DEV)
    for _ in range(steps):
        mid=(lo+hi)/2
        v=q_e8(Xg*mid.unsqueeze(-1).unsqueeze(-1)/Delta)
        kn=(v**2).sum(-1)/2.0
        feas=(kn.sum(-1)<=Kmax)&bool((kn<=kmax).all(-1)) if False else ((kn.sum(-1)<=Kmax)&(kn<=kmax).all(-1))
        lo=torch.where(feas,mid,lo); hi=torch.where(feas,hi,mid)
    v=q_e8(Xg*lo.unsqueeze(-1).unsqueeze(-1)/Delta)
    return v
def run_rung(name,Xtr,Xte,nb,clipfn):
    best=None
    for Delta in np.geomspace(0.3,1.8,22):
        v=clipfn(Xtr,float(Delta))
        Q=(v*float(Delta)).reshape(Xtr.shape[0],-1); X=Xtr.reshape(Xtr.shape[0],-1)
        beta=fit_beta(X,Q); mse=float(((X-Q*beta)**2).mean())
        if best is None or mse<best[0]: best=(mse,float(Delta),beta)
    _,Delta,beta=best
    v=clipfn(Xte,Delta)
    kn=(v**2).sum(-1)/2.0
    Q=(v*Delta*beta).reshape(Xte.shape[0],-1)
    m=metrics(Xte.reshape(Xte.shape[0],-1),Q)
    ovf=float(((kn.sum(-1)> (16 if nb==4 else 32))).float().mean()) if False else None
    return dict(run=name,delta=round(Delta,4),beta=round(beta,4),**m)
def main():
    t00=time.time(); WORK=Path('../exp_opt79/work'); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    lf=open(RES/'step0_79.jsonl','a')
    done={json.loads(l)['run'] for l in open(RES/'step0_79.jsonl')} if (RES/'step0_79.jsonl').exists() else set()
    def log(r): lf.write(json.dumps(r)+'\n'); lf.flush(); print(r,flush=True)
    # DP cum checks for Sphere8 K=33
    _pts,_n2,counts,_off=load_lut(); tab=dp_tables(counts)
    cum8=tab['cum8']
    print('cum8[33] (sum<=32) bits',cum8[33].bit_length(),'cum8[34] (sum<=33) bits',cum8[34].bit_length(),'fits128:',cum8[34]<(1<<128),flush=True)
    g=torch.Generator().manual_seed(123)
    G_test=torch.randn(4096,4096,generator=g).to(DEV)
    gg=torch.Generator(device='cuda').manual_seed(555)
    # Sphere4 rungs
    Xtr4=torch.randn(200000,32,generator=gg,device=DEV).reshape(-1,4,8)
    Xte4=G_test.reshape(-1,32).reshape(-1,4,8)
    rungs4=[
      ('L0_exp78_K16k9_shrink', lambda X,D: shell_clip_encode78(X,D,32)),
      ('L1_K16k9_bisect', lambda X,D: bisect_clip(X,D,16,9)),
      ('L2_K17k9_bisect', lambda X,D: bisect_clip(X,D,17,9)),
      ('L3_K17k17_bisect', lambda X,D: bisect_clip(X,D,17,17)),
    ]
    for name,fn in rungs4:
        if name in done: continue
        log(run_rung(name,Xtr4,Xte4,4,fn))
    # Sphere8 rungs
    gg8=torch.Generator(device='cuda').manual_seed(563)
    Xtr8=torch.randn(200000,64,generator=gg8,device=DEV).reshape(-1,8,8)
    Xte8=G_test.reshape(-1,64).reshape(-1,8,8)
    rungs8=[
      ('S0_exp78_K32k9_shrink', lambda X,D: shell_clip_encode78(X,D,64)),
      ('S1_K32k9_bisect', lambda X,D: bisect_clip(X,D,32,9)),
      ('S2_K32k32_bisect', lambda X,D: bisect_clip(X,D,32,32)),
      ('S3_K33k33_bisect', lambda X,D: bisect_clip(X,D,33,33)),
    ]
    for name,fn in rungs8:
        if name in done: continue
        log(run_rung(name,Xtr8,Xte8,8,fn))
    lf.close(); print('STEP0 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
