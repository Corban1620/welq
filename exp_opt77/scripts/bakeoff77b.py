"""exp77 Part 1 B3: E8_LUT (524288), shell-bound B3a, Pool4 B3b (+Pool8 if triggered)."""
import sys,os,json,math,time,torch
sys.path[:0]=['../exp_opt77/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from e8lib77 import enumerate_e8, shell_counts, q_e8, E8RankIndex, DEV
from pathlib import Path
WORK=Path('../exp_opt77/work'); RES=Path('../exp_opt77/results')
def metrics(G,Q):
    err=(G-Q).float(); den=float((G.float()**2).sum()); mse=float((err**2).sum())
    return dict(sqnr=round(-10*math.log10(max(mse/den,1e-30)),3),rms_pct=round(100*math.sqrt(mse/den),3))
def fit_beta(X,Q):
    Qf=Q.float(); return float((X.float()*Qf).sum()/max(float((Qf*Qf).sum()),1e-30))
def shell_clip_encode(Xg,Delta,Smax,ngroups_blocks):
    """Xg [..., B, 8] -> v (lattice units, clipped), sum ||v_b||^2 <= Smax per group."""
    v=q_e8(Xg/Delta)
    for _ in range(6):
        s=(v**2).sum(dim=(-1,-2))
        bad=s>Smax
        if not bool(bad.any()): break
        alpha=torch.sqrt(torch.clamp(torch.tensor(float(Smax),device=DEV)/s.clamp_min(1e-30),max=1.0))
        # shrink only bad groups: requantize scaled inputs
        Xs=Xg.clone()
        Xs[bad]=Xg[bad]*alpha[bad].view(-1,1,1)
        v2=q_e8(Xs/Delta)
        v=torch.where(bad.view(-1,1,1),v2,v)
    return v
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    lf=open(RES/'bakeoff77b.jsonl','a')
    done={json.loads(l)['run'] for l in open(RES/'bakeoff77b.jsonl')} if (RES/'bakeoff77b.jsonl').exists() else set()
    def log(rec): lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec['run'],rec.get('sqnr'),rec.get('rms_pct'),'%.0fs'%(time.time()-t00),flush=True)
    g=torch.Generator().manual_seed(123)
    G_test=torch.randn(4096,4096,generator=g).to(DEV)
    # ---- E8_LUT 524288 ----
    if (WORK/'E8_LUT.pt').exists():
        d=torch.load(str(WORK/'E8_LUT.pt'),weights_only=False); LUT=d['pts']; n2=d['norm2']
    else:
        t0=time.time(); pts20,n2_20=enumerate_e8(20.0)
        LUT=pts20[:524288].half().contiguous(); n2=n2_20[:524288]
        torch.save(dict(pts=LUT.cpu(),norm2=n2),str(WORK/'E8_LUT.pt'))
        print('LUT built',LUT.shape,'%.0fs'%(time.time()-t0),flush=True)
    LUTg=LUT.to(DEV)
    index=E8RankIndex(LUTg)
    # ---- shell counts & bounds ----
    h=shell_counts(80)  # norm^2=2k
    def conv_pow(h,nb):
        p=np.array([1],dtype=object)
        ha=np.array(h,dtype=object)
        for _ in range(nb): p=np.convolve(p,ha)
        return p
    def find_S(counts,limit_bits):
        cum=np.cumsum(counts); lim=1<<limit_bits
        ks=[i for i,c in enumerate(cum) if c<=lim]
        K=max(ks); return 2*K,int(cum[K])
    c4=conv_pow(h,4); S4,cnt4=find_S(c4,64)
    c8=conv_pow(h,8); S8,cnt8=find_S(c8,128)
    print('S4',S4,'bits',math.log2(cnt4),'S8',S8,'bits',math.log2(cnt8),flush=True)
    # ---- B3a spherical bounds ----
    for run,nb,Smax,dim in [('B3a_Sphere4',4,S4,32),('B3a_Sphere8',8,S8,64)]:
        if run in done: continue
        gg=torch.Generator(device='cuda').manual_seed(555+nb)
        Xtr=torch.randn(200000,dim,generator=gg,device=DEV).reshape(-1,nb,8)
        best=None
        for Delta in np.geomspace(0.3,1.8,22):
            v=shell_clip_encode(Xtr,float(Delta),Smax,nb)
            Q=(v*float(Delta)).reshape(200000,dim); X=Xtr.reshape(200000,dim)
            beta=fit_beta(X,Q); mse=float(((X-Q*beta)**2).mean())
            if best is None or mse<best[0]: best=(mse,float(Delta),beta)
        _,Delta,beta=best
        Xte=G_test.reshape(-1,dim).reshape(-1,nb,8)
        v=shell_clip_encode(Xte,Delta,Smax,nb)
        Q=(v*Delta*beta).reshape(-1,dim)
        m=metrics(G_test.reshape(-1,dim),Q)
        log(dict(run=run,codebook=f'E8_Sphere{nb}',lut_mb=8.0,bpw=2.0,Smax=Smax,delta=round(Delta,4),beta=round(beta,4),
                 codeword_bits=round(math.log2(cnt4 if nb==4 else cnt8),2),**m))
    # ---- B3b Pool4 ----
    def encode_pool(Xg,Delta,modes,index,LUTg):
        """Xg [G,4,8] -> (ranks [G,4] np, mode_idx np, rec fp32 [G,4,8] lattice units)"""
        Gn=Xg.shape[0]
        v=q_e8(Xg/Delta)
        ranks,found=index.lookup(v)
        # shrink not-found blocks until inside LUT
        for _ in range(30):
            if found.all(): break
            bad=~found
            Xg2=Xg.clone(); Xg2[bad]=Xg[bad]*0.92
            v2=q_e8(Xg2/Delta); r2,f2=index.lookup(v2)
            v=torch.where(torch.from_numpy(bad).to(DEV).unsqueeze(-1),v2,v)
            ranks=np.where(bad,r2,ranks); found=np.where(bad,f2,found)
            Xg=Xg2
        w=np.ceil(np.log2(ranks.astype(np.float64)+1)).astype(np.int64)
        w=np.clip(w,0,19)
        modes_np=np.array(modes)  # [Nm,4]
        feasible=np.zeros((Gn,len(modes)),dtype=bool)
        excess=np.zeros((Gn,len(modes)),dtype=np.int64)
        for mi in range(len(modes)):
            feasible[:,mi]=(w<=modes_np[mi]).all(1)
            excess[:,mi]=np.clip(w-modes_np[mi],0,None).sum(1)
        has=feasible.any(1)
        mode_idx=np.where(has,np.argmax(feasible,axis=1),np.argmin(excess,axis=1))
        caps=(1<<modes_np[mode_idx].astype(np.int64))  # [G,4] rank must be < cap
        # clamp blocks with rank>=cap by shrink-requantize
        for _ in range(30):
            bad=ranks>=caps
            if not bad.any(): break
            Xb=Xg.clone()
            bad_t=torch.from_numpy(bad).to(DEV)
            Xb[bad_t]=Xb[bad_t]*0.92
            v2=q_e8(Xb/Delta); r2,f2=index.lookup(v2)
            upd=bad&f2
            v=torch.where(torch.from_numpy(upd).to(DEV).unsqueeze(-1),v2,v)
            ranks=np.where(upd,r2,ranks); Xg=Xb
        rec=LUTg[torch.from_numpy(ranks).to(DEV).long()]
        return ranks,mode_idx,rec
    def pack_pool4(ranks,mode_idx,modes):
        modes_np=np.array(modes)
        u=np.zeros(len(ranks),dtype=np.uint64)
        widths=modes_np[mode_idx]  # [G,4]
        off=np.full(len(ranks),58,dtype=np.int64)
        u|=(mode_idx.astype(np.uint64)<<np.uint64(58))
        for m in range(4):
            off=off-widths[:,m]
            u|=ranks[:,m].astype(np.uint64)<<off.astype(np.uint64)
        return u
    def unpack_pool4(u,modes,LUTg):
        modes_np=np.array(modes)
        hdr=(u>>np.uint64(58)).astype(np.int64)
        widths=modes_np[hdr]
        ranks=np.zeros((len(u),4),dtype=np.int64); off=np.full(len(u),58,dtype=np.int64)
        for m in range(4):
            off=off-widths[:,m]
            ranks[:,m]=((u>>off.astype(np.uint64))&((np.uint64(1)<<widths[:,m].astype(np.uint64))-1)).astype(np.int64) if True else 0
            zero_w=widths[:,m]==0
            ranks[zero_w,m]=0
        rec=LUTg[torch.from_numpy(ranks).to(DEV)]
        return ranks,rec
    def build_modes(ranks_sample,total_bits=58,nmodes=64,per_block=4):
        from collections import Counter
        w=np.ceil(np.log2(ranks_sample.astype(np.float64)+1)).astype(int)
        w=np.clip(w,0,19)
        tuples=[tuple(x) for x in w if x.sum()<=total_bits]
        cnt=Counter(tuples)
        modes=[]
        for tup,c in cnt.most_common():
            t=list(tup); slack=total_bits-sum(t)
            order=np.argsort([-x for x in t])
            i=0
            while slack>0:
                j=order[i%per_block]
                if t[j]<19: t[j]+=1; slack-=1
                i+=1
                if i>1000: break
            mt=tuple(t)
            if mt not in modes: modes.append(mt)
            if len(modes)>=nmodes: break
        # pad variants by moving 1 bit between coords
        base=list(modes); k=0
        while len(modes)<nmodes and base:
            src=list(base[k%len(base)])
            for a in range(per_block):
                for b in range(per_block):
                    if src[a]>0 and src[b]<19:
                        cand=list(src); cand[a]-=1; cand[b]+=1; ct=tuple(cand)
                        if ct not in modes: modes.append(ct)
                        if len(modes)>=nmodes: break
                if len(modes)>=nmodes: break
            k+=1
            if k>10000: break
        return modes[:nmodes]
    if 'B3b_Pool4' not in done:
        gg=torch.Generator(device='cuda').manual_seed(777)
        Xtr=torch.randn(200000,32,generator=gg,device=DEV).reshape(-1,4,8)
        best=None
        for Delta in np.geomspace(0.7,1.8,14):
            v=q_e8(Xtr/float(Delta)); ranks,_f=index.lookup(v)
            modes=build_modes(ranks)
            ranks2,mode_idx,rec=encode_pool(Xtr,float(Delta),modes,index,LUTg)
            Q=(rec*float(Delta)).reshape(200000,32); X=Xtr.reshape(200000,32)
            beta=fit_beta(X,Q); mse=float(((X-Q*beta)**2).mean())
            if best is None or mse<best[0]: best=(mse,float(Delta),beta,modes)
            print(' pool4 Delta',round(float(Delta),3),'mse',round(mse,4),flush=True)
        _,Delta,beta,modes=best
        # final encode test
        Xte=G_test.reshape(-1,32).reshape(-1,4,8)
        t0=time.time()
        ranks,mode_idx,rec=encode_pool(Xte,Delta,modes,index,LUTg)
        u=pack_pool4(ranks,mode_idx,modes)
        ranks2,rec2=unpack_pool4(u,modes,LUTg)
        enc_sec=time.time()-t0
        assert (ranks2==ranks).all(), 'pool4 unpack rank mismatch'
        assert float((rec2-rec).abs().max())==0.0, 'pool4 rec mismatch'
        Q=(rec2*Delta*beta).reshape(-1,32)
        m=metrics(G_test.reshape(-1,32),Q)
        torch.save(dict(modes=np.array(modes),delta=Delta,beta=beta),str(WORK/'pool4_modes.pt'))
        log(dict(run='B3b_Pool4',codebook='E8_Pool4',lut_mb=8.0,bpw=2.0,delta=round(Delta,4),beta=round(beta,4),
                 encode_sec=round(enc_sec,1),n_modes=len(modes),**m))
        pool4_sqnr=m['sqnr']
    else:
        pool4_sqnr=-1
    lf.close(); print('BAKEOFF77B DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
