import sys,os,torch,time,math
sys.path[:0]=['../exp_opt77/scripts']
import numpy as np
from e8lib77 import q_e8, E8RankIndex, DEV
def metrics(G,Q):
    err=(G-Q).float(); den=float((G.float()**2).sum()); mse=float((err**2).sum())
    return dict(sqnr=round(-10*math.log10(max(mse/den,1e-30)),3),rms_pct=round(100*math.sqrt(mse/den),3))
def fit_beta(X,Q):
    Qf=Q.float(); return float((X.float()*Qf).sum()/max(float((Qf*Qf).sum()),1e-30))
def encode_pool(Xg,Delta,modes,index,LUTg):
    Gn=Xg.shape[0]
    v=q_e8(Xg/Delta)
    ranks,found=index.lookup(v)
    print(' found0',found.mean())
    for it in range(15):
        if found.all(): break
        bad=~found
        Xg2=Xg.clone(); Xg2[bad]=Xg[bad]*0.92
        v2=q_e8(Xg2/Delta); r2,f2=index.lookup(v2)
        v=torch.where(torch.from_numpy(bad).to(DEV).unsqueeze(-1),v2,v)
        ranks=np.where(bad,r2,ranks); found=np.where(bad,f2,found)
        Xg=Xg2
    print(' found final',found.mean(),'rankmax',ranks.max(),'corr_v',float((Xg.reshape(-1)*v.reshape(-1)).mean()),'ranks0',ranks[:2,:])
    w=np.clip(np.ceil(np.log2(ranks.astype(np.float64)+1)).astype(np.int64),0,19)
    modes_np=np.array(modes)
    feasible=np.zeros((Gn,len(modes)),dtype=bool); excess=np.zeros((Gn,len(modes)),dtype=np.int64)
    for mi in range(len(modes)):
        feasible[:,mi]=(w<=modes_np[mi]).all(1)
        excess[:,mi]=np.clip(w-modes_np[mi],0,None).sum(1)
    has=feasible.any(1)
    mode_idx=np.where(has,np.argmax(feasible,axis=1),np.argmin(excess,axis=1))
    print(' feasible frac',has.mean())
    caps=(1<<modes_np[mode_idx].astype(np.int64))
    for it in range(15):
        bad=ranks>=caps
        if not bad.any(): break
        Xb=Xg.clone(); bad_t=torch.from_numpy(bad).to(DEV)
        Xb[bad_t]=Xb[bad_t]*0.92
        v2=q_e8(Xb/Delta); r2,f2=index.lookup(v2)
        upd=bad&f2
        v=torch.where(torch.from_numpy(upd).to(DEV).unsqueeze(-1),v2,v)
        ranks=np.where(upd,r2,ranks); Xg=Xb
    print(' post-clamp violations',int((ranks>=caps).sum()),'/',ranks.size)
    print(' pre-rec corr',float((Xg.reshape(-1)*v.reshape(-1)).mean()))
    rec=LUTg[torch.from_numpy(ranks).to(DEV).long()]
    print(' rec corr',float((Xg.reshape(-1)*rec.float().reshape(-1)).mean()),'ranks0f',ranks[:2,:])
    return ranks,mode_idx,rec
def build_modes(ranks_sample,total_bits=58,nmodes=64,per_block=4):
    from collections import Counter
    w=np.clip(np.ceil(np.log2(ranks_sample.astype(np.float64)+1)).astype(int),0,19)
    tuples=[tuple(x) for x in w if x.sum()<=total_bits]
    cnt=Counter(tuples); modes=[]
    for tup,c in cnt.most_common():
        t=list(tup); slack=total_bits-sum(t)
        order=np.argsort([-x for x in t]); i=0
        while slack>0:
            j=order[i%per_block]
            if t[j]<19: t[j]+=1; slack-=1
            i+=1
            if i>1000: break
        mt=tuple(t)
        if mt not in modes: modes.append(mt)
        if len(modes)>=nmodes: break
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
d=torch.load('../exp_opt77/work/E8_LUT.pt',weights_only=False)
LUTg=d['pts'].to(DEV); index=E8RankIndex(LUTg)
g=torch.Generator(device='cuda').manual_seed(777)
Xtr=torch.randn(200000,32,generator=g,device=DEV).reshape(-1,4,8)
Delta=1.0
v=q_e8(Xtr/Delta); ranks,_f=index.lookup(v)
modes=build_modes(ranks)
print('modes[:6]',modes[:6],'n',len(modes))
ranks2,mode_idx,rec=encode_pool(Xtr,Delta,modes,index,LUTg)
Q=(rec*Delta).reshape(200000,32); X=Xtr.reshape(200000,32)
beta=fit_beta(X,Q)
print('beta',beta,'metrics',metrics(X,Q*beta),'rec rms',float(rec.square().mean().sqrt()))
modes_np=np.array(modes)
u=np.zeros(len(ranks2),dtype=np.uint64); widths=modes_np[mode_idx]; off=np.full(len(ranks2),58,dtype=np.int64)
u|=(mode_idx.astype(np.uint64)<<np.uint64(58))
for m in range(4):
    off=off-widths[:,m]; u|=ranks2[:,m].astype(np.uint64)<<off.astype(np.uint64)
hdr=(u>>np.uint64(58)).astype(np.int64)
print('hdr match',bool((hdr==mode_idx).all()))
ranks3=np.zeros_like(ranks2); off=np.full(len(ranks2),58,dtype=np.int64)
for m in range(4):
    off=off-widths[:,m]
    ranks3[:,m]=((u>>off.astype(np.uint64))&((np.uint64(1)<<widths[:,m].astype(np.uint64))-1)).astype(np.int64)
print('pack roundtrip mismatch count',int((ranks3!=ranks2).sum()),'/',ranks2.size)
bad=np.argwhere(ranks3!=ranks2)
print('first bad',bad[:5] if len(bad) else None)
if len(bad):
    i,j=bad[0]; print('row',i,'widths',widths[i],'ranks',ranks2[i],'got',ranks3[i],'mode',mode_idx[i])
