import sys,torch
sys.path[:0]=['../exp_opt79/scripts']
import numpy as np
from sphere79 import dp_tables79, pack4_79, unpack4_79, sigma3, _po_qo
counts=np.array([1]+[240*sigma3(k) for k in range(1,18)],dtype=np.int64)
tab=dp_tables79(counts); po,qo=_po_qo(tab); C1,C2,cum4=tab['C1'],tab['C2'],tab['cum4']
rng=np.random.default_rng(2)
G=200000
ks=rng.integers(0,18,size=(G,4))
bad=ks.sum(1)>17
while bad.any():
    ks[bad]=rng.integers(0,18,size=(int(bad.sum()),4)); bad=ks.sum(1)>17
rw=np.stack([rng.integers(0,counts[ks[:,i]]) for i in range(4)],axis=1)
# exact representability filter
s01=ks[:,0]+ks[:,1]; s23=ks[:,2]+ks[:,3]; K=ks.sum(1)
i01=po[ks[:,0],s01]+rw[:,0]*np.array(C1,dtype=np.int64)[ks[:,1]]+rw[:,1]
i23=po[ks[:,2],s23]+rw[:,2]*np.array(C1,dtype=np.int64)[ks[:,3]]+rw[:,3]
within=qo[s01,np.clip(K,0,17)].astype(object)+i01.astype(object)*np.array(C2,dtype=object)[s23]+i23.astype(object)
cumK=np.array([cum4[k] for k in K],dtype=object)
exact_rank=within+cumK
representable=exact_rank<(1<<64)
print('representable frac',float(representable.mean()),'K17 frac',float((K==17).mean()))
u=pack4_79(rw,ks,tab)
rw2,k2=unpack4_79(u,tab)
ok=(rw2==rw).all(1)&(k2==ks).all(1)
print('roundtrip ok on representable:',float(ok[representable].mean()),'on overflow tuples:',float(ok[~representable].mean()) if (~representable).any() else None)
badidx=np.where(~ok&representable)[0]
if len(badidx):
    i=badidx[0]; print('first bad representable',i,'ks',ks[i],'rw',rw[i],'->',k2[i],rw2[i],'exactrank',int(exact_rank[i]),'u',int(u[i]))
