"""exp77 Part 1 (B0/B1/B2): Gaussian RD bake-off on G_test (4096x4096, seed123).
Trains on separate G_train streams. Checkpointed results/bakeoff77.jsonl."""
import sys,os,json,math,time,torch
sys.path[:0]=['../exp_opt77/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
from e8lib77 import enumerate_e8, DEV
from pathlib import Path
WORK=Path('../exp_opt77/work'); RES=Path('../exp_opt77/results')
def metrics(G,Q):
    err=(G-Q).float()
    den=float((G.float()**2).sum()); mse=float((err**2).sum())
    return dict(sqnr=round(-10*math.log10(max(mse/den,1e-30)),3),rms_pct=round(100*math.sqrt(mse/den),3))
def quant8(X,C,srch):
    idx=S8.nearest8(X.reshape(-1,8),C,srch)
    return C[idx].float().reshape(X.shape),idx
def fit_beta(X,Q):
    return float((X.float()*Q).sum()/max(float((Q*Q).sum()),1e-30))
def assign_chunked(X,Cfp16,rows=16384,cols=16384):
    """Exact NN (euclidean) X [N,D] fp32 GPU vs C [K,D] fp16. Returns idx int64."""
    K=Cfp16.shape[0]; Ct=Cfp16.float().T.contiguous(); cn=(Ct.float()**2).sum(0)
    out=torch.empty(X.shape[0],dtype=torch.int64,device=DEV)
    for i0 in range(0,X.shape[0],rows):
        xb=X[i0:i0+rows]
        best=None; bi=None
        for j0 in range(0,K,cols):
            sc=2.0*(xb@Ct[:,j0:j0+cols])-cn[j0:j0+cols][None,:]
            v,j=sc.max(1)
            if best is None: best,bi=v,j0+j
            else:
                m=v>best; best=torch.where(m,v,best); bi=torch.where(m,j0+j,bi)
        out[i0:i0+rows]=bi
    return out
def lloyd(Xgen_chunks,K,dim,initC,epochs_desc):
    C=initC.float().clone()
    for ep,chunks in enumerate(Xgen_chunks):
        sums=torch.zeros_like(C); cnts=torch.zeros(K,device=DEV)
        for X in chunks:
            idx=assign_chunked(X,C.half())
            sums.index_add_(0,idx,X.float()); cnts.index_add_(0,idx,torch.ones(len(X),device=DEV))
        live=cnts>0
        C=torch.where(live[:,None],sums/cnts.clamp_min(1)[:,None],C)
        print(f'  lloyd epoch{ep}: active {float(live.float().mean()):.3f}',flush=True)
    return C,cnts
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    lf=open(RES/'bakeoff77.jsonl','a')
    done={json.loads(l)['run'] for l in open(RES/'bakeoff77.jsonl')} if (RES/'bakeoff77.jsonl').exists() else set()
    def log(rec): lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec['run'],rec.get('sqnr'),rec.get('rms_pct'),'%.0fs'%(time.time()-t00),flush=True)
    g=torch.Generator().manual_seed(123)
    G_test=torch.randn(4096,4096,generator=g).to(DEV)
    C_old=S8.prepare_codebook(DEV); srch_old=S8.make_search(C_old)
    def rand_train(nvec,dim,seed):
        gg=torch.Generator(device='cuda').manual_seed(seed)
        return torch.randn(nvec,dim,generator=gg,device=DEV)
    Xtr8=rand_train(262144,8,999)
    Xte8=G_test.reshape(-1,8)
    # ---- B0 ----
    if 'B0' not in done:
        Qtr,_=quant8(Xtr8,C_old,srch_old); beta=fit_beta(Xtr8,Qtr)
        Qte,_=quant8(Xte8,C_old,srch_old)
        m_raw=metrics(Xte8,Qte); m_beta=metrics(Xte8,Qte*beta)
        log(dict(run='B0',codebook='C_old',lut_mb=1.0,bpw=2.0,beta=round(beta,4),raw=m_raw,**m_beta))
    # ---- B1a exact E8 (centered + shifted) ----
    pts12,n2_12=enumerate_e8(12.0)
    cands={}
    cands['centered']=pts12[:65536]
    import numpy as np
    pall=pts12.cpu().numpy()
    pshift=pall+0.25
    n2s=(pshift**2).sum(1)
    order=np.lexsort((pshift[:,7],pshift[:,6],pshift[:,5],pshift[:,4],pshift[:,3],pshift[:,2],pshift[:,1],pshift[:,0],n2s))
    cands['shift025']=torch.from_numpy(pshift[order][:65536].astype(np.float32)).to(DEV)
    best_exact=None
    for name,Cunit in cands.items():
        Cunit=Cunit.half()
        sr=S8.make_search(Cunit)
        best=None
        for Delta in np.geomspace(0.15,1.4,26):
            Qtr,_=quant8(Xtr8/Delta,Cunit,sr); Qtr=Qtr*Delta
            beta=fit_beta(Xtr8,Qtr)
            mse=float(((Xtr8-Qtr*beta)**2).mean())
            if best is None or mse<best[0]: best=(mse,float(Delta),beta)
        mse,Delta,beta=best
        Qte,_=quant8(Xte8/Delta,Cunit,sr); m=metrics(Xte8,Qte*Delta*beta)
        run=f'B1a_{name}'
        if run not in done: log(dict(run=run,codebook='E8_exact_'+name,lut_mb=1.0,bpw=2.0,delta=Delta,beta=round(beta,4),**m))
        if best_exact is None or m['sqnr']>best_exact[0]: best_exact=(m['sqnr'],name,Cunit.cpu(),Delta,beta,m)
        print(run,'delta',round(Delta,4),'beta',round(beta,4),m,flush=True)
    if 'B1a' not in done:
        torch.save(dict(C=best_exact[2],delta=best_exact[3],beta=best_exact[4],which=best_exact[1]),str(WORK/'E8_exact.pt'))
    # ---- B1b Lloyd from exact ----
    if 'B1b' not in done:
        _,name0,Cunit0,Delta0,beta0,_m=best_exact
        Cinit=(Cunit0.float()*Delta0).half().to(DEV)
        def gen_chunks(seed0,nch=10,per=2000000):
            out=[]
            for i in range(nch): out.append(rand_train(per,8,seed0+i))
            return out
        Clloyd,cnts=lloyd([gen_chunks(2000)],65536,8,Cinit,'ep0')
        Clloyd,cnts=lloyd([gen_chunks(3000)],65536,8,Clloyd.half(),'ep1')
        active=float((cnts>0).float().mean())
        sr=S8.make_search(Clloyd.half())
        best=None
        for s in np.geomspace(0.8,1.25,13):
            Qtr,_=quant8(Xtr8,Clloyd.half(),sr); Qtr=Qtr*float(s)
            beta=fit_beta(Xtr8,Qtr); mse=float(((Xtr8-Qtr*beta)**2).mean())
            if best is None or mse<best[0]: best=(mse,float(s),beta)
        _,s_star,beta=best
        Qte,_=quant8(Xte8,Clloyd.half(),sr); m=metrics(Xte8,Qte*s_star*beta)
        torch.save(dict(C=(Clloyd*s_star).half().cpu(),beta=beta,active_frac=active),str(WORK/'E8_lloyd.pt'))
        log(dict(run='B1b',codebook='E8_Lloyd_1MB',lut_mb=1.0,bpw=2.0,scale=round(s_star,4),beta=round(beta,4),active_frac=round(active,4),**m))
    # ---- B2 SF_VQ16 + SF_VQ12 ----
    def sf_train(dim,K,seed0,epochs=2):
        gg=torch.Generator(device='cuda').manual_seed(seed0)
        x0=torch.randn(200000,dim,generator=gg,device=DEV).abs()
        init=x0[torch.randperm(200000,device=DEV)[:K]].clone()
        Cpos=init
        for ep in range(epochs):
            sums=torch.zeros_like(Cpos); cnts=torch.zeros(K,device=DEV)
            for ci in range(10):
                X=torch.randn(2000000,dim,generator=gg,device=DEV).abs()
                idx=assign_chunked(X,Cpos.half())
                sums.index_add_(0,idx,X); cnts.index_add_(0,idx,torch.ones(len(X),device=DEV))
            live=cnts>0
            Cpos=torch.where(live[:,None],sums/cnts.clamp_min(1)[:,None],Cpos)
            if ep<epochs-1:
                dead=(~live).nonzero().flatten()
                if len(dead)>0:
                    fresh=torch.randn(int(len(dead))*4,dim,generator=gg,device=DEV).abs()
                    pick=fresh[torch.randperm(len(fresh),device=DEV)[:len(dead)]]
                    Cpos[dead]=pick
            print(f'  SF{dim} epoch{ep} active {float(live.float().mean()):.3f}',flush=True)
        return Cpos,cnts
    if 'B2_SF16' not in done:
        Cpos,cnts=sf_train(16,65536,777,epochs=4)
        active=float((cnts>0).float().mean())
        Xtr16=rand_train(262144,16,888)
        idx_tr=assign_chunked(Xtr16.abs(),Cpos.half())
        qtr=torch.sign(Xtr16)*Cpos[idx_tr]
        beta=fit_beta(Xtr16,qtr)
        Xte16=G_test.reshape(-1,16)
        idx_te=assign_chunked(Xte16.abs(),Cpos.half())
        qte=torch.sign(Xte16)*Cpos[idx_te]
        m=metrics(Xte16,qte*beta)
        torch.save(dict(C_pos=(Cpos*beta).half().cpu(),beta=beta,active_frac=active),str(WORK/'Cpos16.pt'))
        log(dict(run='B2_SF16',codebook='SF_VQ16',lut_mb=2.0,bpw=2.0,beta=round(beta,4),active_frac=round(active,4),**m))
    if 'B2_SF12' not in done:
        Cpos12,cnts12=sf_train(12,4096,778,epochs=4)
        active12=float((cnts12>0).float().mean())
        Xtr12=rand_train(262144,12,889)
        idx_tr=assign_chunked(Xtr12.abs(),Cpos12.half()); qtr=torch.sign(Xtr12)*Cpos12[idx_tr]; beta=fit_beta(Xtr12,qtr)
        # trim to multiple: G_test flat length divisible by 12? 16777216%12 != 0 -> use first floor
        n12=(G_test.numel()//12)*12; Xf=G_test.reshape(-1)[:n12].reshape(-1,12)
        idx_te=assign_chunked(Xf.abs(),Cpos12.half()); qte=torch.sign(Xf)*Cpos12[idx_te]
        m=metrics(Xf,qte*beta)
        torch.save(dict(C_pos=(Cpos12*beta).half().cpu(),beta=beta,active_frac=active12),str(WORK/'Cpos12.pt'))
        log(dict(run='B2_SF12',codebook='SF_VQ12',lut_mb=0.094,bpw=2.0,beta=round(beta,4),active_frac=round(active12,4),trimmed=True,**m))
    lf.close(); print('BAKEOFF77 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
