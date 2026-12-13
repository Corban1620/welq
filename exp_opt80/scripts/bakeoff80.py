"""exp80 Part 1 verification: K17_sub on G_test (bisect clip with allowed-feasibility)."""
import sys,os,json,math,time,torch
sys.path[:0]=['../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from e8lib77 import q_e8, DEV
from sphere79 import LeaderCoder, bisect_clip79
from sphere80 import build_k17sub, pack4_80, unpack4_80
from pathlib import Path
WORK=Path('../exp_opt80/work'); RES=Path('../exp_opt80/results')
def metrics(G,Q):
    err=(G-Q).float(); den=float((G.float()**2).sum()); mse=float((err**2).sum())
    return dict(sqnr=round(-10*math.log10(max(mse/den,1e-30)),3),rms_pct=round(100*math.sqrt(mse/den),3))
def fit_beta(X,Q):
    Qf=Q.float(); return float((X.float()*Qf).sum()/max(float((Qf*Qf).sum()),1e-30))
@torch.no_grad()
def bisect_allowed(Xg,Delta,ALLOWED):
    """Bisection rho with feasibility (sum k<=16) | (sum==17 & ALLOWED[k0,k1,k2]). Xg [G,4,8]."""
    Gn=Xg.shape[0]
    lo=torch.zeros(Gn,device=DEV); hi=torch.ones(Gn,device=DEV)
    def feas_of(v):
        kn=((v**2).sum(-1)/2.0).round().long()
        s=kn.sum(-1)
        k3=17-kn[:,0]-kn[:,1]-kn[:,2]
        kk=torch.stack([kn[:,0].clamp(0,17),kn[:,1].clamp(0,17),kn[:,2].clamp(0,17)],dim=1)
        allowed=ALLOWED[kk[:,0],kk[:,1],kk[:,2]]&(k3>=0)&(k3<=17)
        return (s<=16)|((s==17)&allowed)
    for _ in range(8):
        mid=(lo+hi)/2
        v=q_e8(Xg*mid.view(-1,1,1)/Delta)
        lo=torch.where(feas_of(v),mid,lo); hi=torch.where(feas_of(v),hi,mid)
    return q_e8(Xg*lo.view(-1,1,1)/Delta)
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    lf=open(RES/'bakeoff80.jsonl','a')
    done={json.loads(l)['run'] for l in open(RES/'bakeoff80.jsonl')} if (RES/'bakeoff80.jsonl').exists() else set()
    def log(rec): lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec['run'],rec.get('sqnr'),'%.0fs'%(time.time()-t00),flush=True)
    sub=build_k17sub()
    print('allowed',len(sub['allowed']),'of 1140 tuples; states filled frac',round(sub['frac_states'],4),'used bits cap',sub['used'].bit_length(),flush=True)
    torch.save(dict(allowed=np.array(sub['allowed']),offsets=np.array(sub['offsets'],dtype=object),used=sub['used'],R17=sub['R17']),str(WORK/'k17sub.pt'))
    coder=LeaderCoder(17)
    g=torch.Generator().manual_seed(123)
    G_test=torch.randn(4096,4096,generator=g).to(DEV)
    gg=torch.Generator(device='cuda').manual_seed(555)
    Xtr=torch.randn(200000,32,generator=gg,device=DEV).reshape(-1,4,8)
    Xte=G_test.reshape(-1,32).reshape(-1,4,8)
    if 'Sphere4K17sub' not in done:
        best=None
        for Delta in np.geomspace(0.3,1.8,22):
            v=bisect_allowed(Xtr,float(Delta),sub['ALLOWED_GPU'])
            Q=(v*float(Delta)).reshape(200000,32); X=Xtr.reshape(200000,32)
            beta=fit_beta(X,Q); mse=float(((X-Q*beta)**2).mean())
            if best is None or mse<best[0]: best=(mse,float(Delta),beta)
        _,Delta,beta=best
        # unconstrained K17 encode for mass-accepted fraction
        v_unc=bisect_clip79(Xte,Delta,17)
        ks_unc=np.round(((v_unc.cpu().numpy()**2).sum(-1)/2)).astype(np.int64)
        s17=ks_unc.sum(1)==17
        k0=np.clip(ks_unc[:,0],0,17); k1=np.clip(ks_unc[:,1],0,17); k2=np.clip(ks_unc[:,2],0,17)
        AL=sub['ALLOWED_GPU'].cpu().numpy()
        mass_acc=float(AL[k0[s17],k1[s17],k2[s17]].mean()) if s17.any() else 1.0
        t0=time.time()
        v=bisect_allowed(Xte,Delta,sub['ALLOWED_GPU'])
        ks,rw=coder.encode(v.reshape(-1,8).cpu().numpy())
        ks=ks.reshape(-1,4); rw=rw.reshape(-1,4)
        assert (ks.sum(1)<=17).all()
        u=pack4_80(rw,ks,sub)
        rw2,k2=unpack4_80(u,sub['tab'],sub)
        assert (rw2==rw).all() and (k2==ks).all(), 'K17sub unpack mismatch'
        Vrec=coder.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(-1,4,8)
        Vrec_t=torch.from_numpy(Vrec).to(DEV)
        biterr=float((Vrec_t-v).abs().max())
        assert biterr==0.0
        Q=(Vrec_t*Delta*beta).reshape(-1,32)
        m=metrics(G_test.reshape(-1,32),Q)
        log(dict(run='Sphere4K17sub',delta=round(Delta,4),beta=round(beta,4),
                 states_filled_frac=round(float(sub['frac_states']),4),mass17_accepted=round(mass_acc,4),
                 frac_K17_groups=round(float(s17.mean()),4),bit_error=biterr,sec=round(time.time()-t0,1),bpw=2.0,**m))
    lf.close(); print('BAKEOFF80 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
