"""exp78 Part 1: exact Sphere4/8 pack/unpack verification on G_test (seed123)."""
import sys,os,json,math,time,torch
sys.path[:0]=['../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from e8lib77 import q_e8, E8RankIndex, DEV
from sphere78 import load_lut, dp_tables, pack4, unpack4, pack8_py, unpack8_py, shell_clip_encode78
from pathlib import Path
WORK=Path('../exp_opt78/work'); RES=Path('../exp_opt78/results')
def metrics(G,Q):
    err=(G-Q).float(); den=float((G.float()**2).sum()); mse=float((err**2).sum())
    return dict(sqnr=round(-10*math.log10(max(mse/den,1e-30)),3),rms_pct=round(100*math.sqrt(mse/den),3))
def fit_beta(X,Q):
    Qf=Q.float(); return float((X.float()*Qf).sum()/max(float((Qf*Qf).sum()),1e-30))
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    lf=open(RES/'bakeoff78.jsonl','a')
    done={json.loads(l)['run'] for l in open(RES/'bakeoff78.jsonl')} if (RES/'bakeoff78.jsonl').exists() else set()
    def log(rec): lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec['run'],rec.get('sqnr'),rec.get('rms_pct'),'%.0fs'%(time.time()-t00),flush=True)
    LUTcpu,n2,counts,offsets=load_lut()
    tab=dp_tables(counts)
    print('counts',counts,'sum<=16 C4 <2^64:',tab['cum4'][17]<(1<<64),'cum4[17] bits',tab['cum4'][17].bit_length(),'K17 capacity', (1<<64)-tab['cum4'][17] if tab['cum4'][17]<(1<<64) else 'OVERFLOW','sum<=32 C8 <2^128:',tab['cum8'][33]<(1<<128),flush=True)
    LUT=LUTcpu.to(DEV); index=E8RankIndex(LUT)
    k_of_rank=(n2//2)
    g=torch.Generator().manual_seed(123)
    G_test=torch.randn(4096,4096,generator=g).to(DEV)
    def ranks_of(v):
        r,found=index.lookup(v)
        return r,found
    for run,nb,Smax,dim in [('Sphere4',4,32,32),('Sphere8',8,64,64)]:
        if run in done: 
            print('skip',run,flush=True); continue
        gg=torch.Generator(device='cuda').manual_seed(555+nb)
        Xtr=torch.randn(200000,dim,generator=gg,device=DEV).reshape(-1,nb,8)
        best=None
        for Delta in np.geomspace(0.3,1.8,22):
            v=shell_clip_encode78(Xtr,float(Delta),Smax)
            Q=(v*float(Delta)).reshape(200000,dim); X=Xtr.reshape(200000,dim)
            beta=fit_beta(X,Q); mse=float(((X-Q*beta)**2).mean())
            if best is None or mse<best[0]: best=(mse,float(Delta),beta)
        _,Delta,beta=best
        Xte=G_test.reshape(-1,dim).reshape(-1,nb,8)
        t0=time.time()
        v=shell_clip_encode78(Xte,Delta,Smax)
        ranks,found=ranks_of(v)
        assert found.all(), f'{run}: {(~found).sum()} points outside LUT after clip'
        ks=k_of_rank[ranks]
        assert (ks.sum(1)<=Smax//2).all(), f'{run}: shell constraint violated'
        ranks_w=ranks-offsets[ks]
        if nb==4:
            u=pack4(ranks_w,ks,tab,offsets)
            ranks2w,ks2=unpack4(u,tab,offsets)
            assert (ranks2w==ranks_w).all() and (ks2==ks).all(), 'Sphere4 unpack mismatch'
            rec=LUT[torch.from_numpy(offsets[ks2]+ranks2w).to(DEV).long()]
            biterr=float((rec.float()-v.float()).abs().max())
            assert biterr==0.0
            sec=time.time()-t0
            Q=(rec*Delta*beta).reshape(-1,dim)
            m=metrics(G_test.reshape(-1,dim),Q)
            log(dict(run=run+'_packverify',sqnr=m['sqnr'],rms_pct=m['rms_pct'],delta=round(Delta,4),beta=round(beta,4),
                     lut_mb=round(522001*8/2**20,3),bpw=2.0,bit_error=biterr,sec=round(sec,1),n_groups=int(u.shape[0])))
        else:
            hi,lo=pack8_py(ranks_w.tolist(),ks.tolist(),tab)
            ranks2w,ks2=unpack8_py(hi,lo,tab)
            assert (ranks2w==ranks_w).all() and (ks2==ks).all(), 'Sphere8 unpack mismatch'
            rec=LUT[torch.from_numpy(offsets[ks2]+ranks2w).to(DEV).long()]
            biterr=float((rec.float()-v.float()).abs().max())
            assert biterr==0.0
            sec=time.time()-t0
            Q=(rec*Delta*beta).reshape(-1,dim)
            m=metrics(G_test.reshape(-1,dim),Q)
            log(dict(run=run+'_packverify',sqnr=m['sqnr'],rms_pct=m['rms_pct'],delta=round(Delta,4),beta=round(beta,4),
                     lut_mb=round(522001*8/2**20,3),bpw=2.0,bit_error=biterr,sec=round(sec,1),n_groups=int(hi.shape[0])))
    lf.close(); print('BAKEOFF78 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
