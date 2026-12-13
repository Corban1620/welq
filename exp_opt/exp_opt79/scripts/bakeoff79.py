"""exp79 Part 1: Leader-enumerative Sphere4 (K17, capacity repair) + Sphere8 (K32) pack verification on G_test."""
import sys,os,json,math,time,torch
sys.path[:0]=['../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from e8lib77 import q_e8, DEV
from sphere79 import LeaderCoder, dp_tables79, pack4_79, unpack4_79, bisect_clip79, sigma3, _po_qo
from sphere79 import pack8_79 as pack8_py, unpack8_79 as unpack8_py
from pathlib import Path
WORK=Path('../exp_opt79/work'); RES=Path('../exp_opt79/results')
def metrics(G,Q):
    err=(G-Q).float(); den=float((G.float()**2).sum()); mse=float((err**2).sum())
    return dict(sqnr=round(-10*math.log10(max(mse/den,1e-30)),3),rms_pct=round(100*math.sqrt(mse/den),3))
def fit_beta(X,Q):
    Qf=Q.float(); return float((X.float()*Qf).sum()/max(float((Qf*Qf).sum()),1e-30))
def encode_groups_repaired(Xg,Delta,Kmax,coder,tab,G):
    """Bisect-clip encode -> leader ranks -> Sphere4 pack with K17 capacity repair. Returns (packed uint64, Vrec_gpu, overflow_frac)."""
    v=bisect_clip79(Xg,Delta,Kmax)
    Gn=Xg.shape[0]
    for rep in range(25):
        ks,rw=coder.encode(v.reshape(-1,8).cpu().numpy())
        ks=ks.reshape(Gn,G); rw=rw.reshape(Gn,G)
        # exact rank check for K=17 groups via Python ints
        po,qo=_po_qo(tab); C2=tab['C2']; cum4=tab['cum4']
        Ksum=ks.sum(1)
        over=np.zeros(Gn,dtype=bool)
        idx17=np.where(Ksum==17)[0]
        if len(idx17):
            k0,k1,k2,k3=[ks[idx17,i] for i in range(4)]
            r0,r1,r2,r3=[rw[idx17,i] for i in range(4)]
            s01=k0+k1; s23=k2+k3
            C1=tab['C1']
            i01=po[k0,s01]+r0*np.array(C1,dtype=np.int64)[k1]+r1
            i23=po[k2,s23]+r2*np.array(C1,dtype=np.int64)[k3]+r3
            within=qo[s01,17]+i01.astype(np.uint64)*np.array(C2,dtype=np.uint64)[s23]+i23.astype(np.uint64)
            ranks17=[int(cum4[17])+int(w) for w in within]
            over[idx17]=np.array([r>=(1<<64) for r in ranks17])
        if not over.any(): break
        Xg=Xg.clone(); Xg[over]=Xg[over]*0.97
        v=bisect_clip79(Xg,Delta,Kmax)
    ks,rw=coder.encode(v.reshape(-1,8).cpu().numpy())
    ks=ks.reshape(Gn,G); rw=rw.reshape(Gn,G)
    u=pack4_79(rw,ks,tab)
    return u,v,ks,rw,float(over.mean()) if 'over' in dir() else 0.0
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    lf=open(RES/'bakeoff79.jsonl','a')
    done={json.loads(l)['run'] for l in open(RES/'bakeoff79.jsonl')} if (RES/'bakeoff79.jsonl').exists() else set()
    def log(rec): lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec['run'],rec.get('sqnr'),'%.0fs'%(time.time()-t00),flush=True)
    coder=LeaderCoder(17)
    counts=np.array([1]+[240*sigma3(k) for k in range(1,18)],dtype=np.int64)
    tab=dp_tables79(counts)
    print('leaders',coder.stored_bytes(),'cum4[17]bits',tab['cum4'][17].bit_length(),'K17 capacity frac',round(((1<<64)-tab['cum4'][17])/max(tab['C4'][17],1),4) if False else round(((1<<64)-tab['cum4'][17])/(tab['cum4'][18]-tab['cum4'][17]),4),flush=True)
    g=torch.Generator().manual_seed(123)
    G_test=torch.randn(4096,4096,generator=g).to(DEV)
    # Sphere4 K17
    if 'Sphere4K17' not in done:
        gg=torch.Generator(device='cuda').manual_seed(555)
        Xtr=torch.randn(200000,32,generator=gg,device=DEV).reshape(-1,4,8)
        best=None
        for Delta in np.geomspace(0.3,1.8,22):
            v=bisect_clip79(Xtr,float(Delta),17)
            Q=(v*float(Delta)).reshape(200000,32); X=Xtr.reshape(200000,32)
            beta=fit_beta(X,Q); mse=float(((X-Q*beta)**2).mean())
            if best is None or mse<best[0]: best=(mse,float(Delta),beta)
        _,Delta,beta=best
        Xte=G_test.reshape(-1,32).reshape(-1,4,8)
        t0=time.time()
        u,v,ks,rw,ovf=encode_groups_repaired(Xte,Delta,17,coder,tab,4)
        rw2,k2=unpack4_79(u,tab)
        assert (rw2==rw.reshape(-1,4)).all() and (k2==ks.reshape(-1,4)).all(), 'Sphere4K17 unpack mismatch'
        # decode via leader coder
        Vrec=coder.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(-1,4,8)
        Vrec_t=torch.from_numpy(Vrec).to(DEV)
        biterr=float((Vrec_t-v).abs().max())
        assert biterr==0.0, f'bit error {biterr}'
        Q=(Vrec_t*Delta*beta).reshape(-1,32)
        m=metrics(G_test.reshape(-1,32),Q)
        log(dict(run='Sphere4K17',delta=round(Delta,4),beta=round(beta,4),overflow_frac=round(ovf,4),
                 lut_bytes=coder.stored_bytes()['int8_bytes'],nibble_bytes=coder.stored_bytes()['nibble_bytes'],
                 bit_error=biterr,sec=round(time.time()-t0,1),bpw=2.0,**m))
    # Sphere8 K32
    if 'Sphere8K32' not in done:
        gg8=torch.Generator(device='cuda').manual_seed(563)
        Xtr8=torch.randn(200000,64,generator=gg8,device=DEV).reshape(-1,8,8)
        best=None
        for Delta in np.geomspace(0.3,1.8,22):
            v=bisect_clip79(Xtr8,float(Delta),32)
            Q=(v*float(Delta)).reshape(200000,64); X=Xtr8.reshape(200000,64)
            beta=fit_beta(X,Q); mse=float(((X-Q*beta)**2).mean())
            if best is None or mse<best[0]: best=(mse,float(Delta),beta)
        _,Delta,beta=best
        Xte8=G_test.reshape(-1,64).reshape(-1,8,8)
        t0=time.time()
        v=bisect_clip79(Xte8,Delta,32)
        Gn=Xte8.shape[0]
        ks,rw=coder.encode(v.reshape(-1,8).cpu().numpy())
        ks=ks.reshape(Gn,8); rw=rw.reshape(Gn,8)
        assert (ks.sum(1)<=32).all()
        hi,lo=pack8_py(rw.tolist(),ks.tolist(),tab)
        rw2,k2=unpack8_py(hi,lo,tab)
        assert (rw2==rw).all() and (k2==ks).all(), 'Sphere8 unpack mismatch'
        Vrec=coder.decode(k2.reshape(-1),rw2.reshape(-1)).reshape(-1,8,8)
        Vrec_t=torch.from_numpy(Vrec).to(DEV)
        biterr=float((Vrec_t-v).abs().max())
        assert biterr==0.0
        Q=(Vrec_t*Delta*beta).reshape(-1,64)
        m=metrics(G_test.reshape(-1,64),Q)
        log(dict(run='Sphere8K32',delta=round(Delta,4),beta=round(beta,4),
                 lut_bytes=coder.stored_bytes()['int8_bytes'],nibble_bytes=coder.stored_bytes()['nibble_bytes'],
                 bit_error=biterr,sec=round(time.time()-t0,1),bpw=2.0,**m))
    lf.close(); print('BAKEOFF79 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
