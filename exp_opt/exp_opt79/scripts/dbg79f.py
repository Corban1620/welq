import sys,torch
sys.path[:0]=['../exp_opt79/scripts']
import numpy as np
from sphere79 import dp_tables79, pack4_79, unpack4_79, sigma3, _po_qo
counts=np.array([1]+[240*sigma3(k) for k in range(1,18)],dtype=np.int64)
tab=dp_tables79(counts)
rng=np.random.default_rng(2)
G=200000
ks=rng.integers(0,18,size=(G,4))
bad=ks.sum(1)>17
while bad.any():
    ks[bad]=rng.integers(0,18,size=(int(bad.sum()),4)); bad=ks.sum(1)>17
rw=np.stack([rng.integers(0,counts[ks[:,i]]) for i in range(4)],axis=1)
u=pack4_79(rw,ks,tab)
rw2,k2=unpack4_79(u,tab)
ok=(rw2==rw).all(1)&(k2==ks).all(1)
print('roundtrip frac',float(ok.mean()),'K17 frac',float((ks.sum(1)==17).mean()),'bad among K17',float((~ok[ks.sum(1)==17]).mean()) if (ks.sum(1)==17).any() else None)
badidx=np.where(~ok)[0]
if len(badidx):
    i=badidx[0]; print('first bad',i,'ks',ks[i],'rw',rw[i],'->',k2[i],rw2[i],'u',int(u[i]))
    # exact rank via python ints
    po,qo=_po_qo(tab); C1,C2,cum4=tab['C1'],tab['C2'],tab['cum4']
    kk=ks[i]; rr=rw[i]
    s01=kk[0]+kk[1]; s23=kk[2]+kk[3]
    i01=int(po[kk[0],s01])+int(rr[0])*C1[kk[1]]+int(rr[1])
    i23=int(po[kk[2],s23])+int(rr[2])*C1[kk[3]]+int(rr[3])
    rank=cum4[17]+int(qo[s01,17])+i01*C2[s23]+i23 if kk.sum()==17 else None
    print('exact rank',rank,'2^64',1<<64,'cum4[17]',cum4[17],'within', (int(qo[s01,17])+i01*C2[s23]+i23) if kk.sum()==17 else None)
