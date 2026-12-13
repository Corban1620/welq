import sys,torch
sys.path[:0]=['../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts']
import numpy as np
from sphere79 import dp_tables79, sigma3
from sphere79 import pack8_79 as pack8_py, unpack8_79 as unpack8_py
counts=np.array([1]+[240*sigma3(k) for k in range(1,18)],dtype=np.int64)
tab=dp_tables79(counts)
rng=np.random.default_rng(1)
G=3000
ks=rng.integers(0,18,size=(G,8))
bad=ks.sum(1)>32
while bad.any():
    ks[bad]=rng.integers(0,18,size=(int(bad.sum()),8)); bad=ks.sum(1)>32
rw=np.stack([rng.integers(0,counts[ks[:,i]]) for i in range(8)],axis=1)
hi,lo=pack8_py(rw.tolist(),ks.tolist(),tab)
rw2,k2=unpack8_py(hi,lo,tab)
print('roundtrip ok:',bool((rw2==rw).all() and (k2==ks).all()))
badidx=np.argwhere((rw2!=rw)|(k2!=ks))
print('n bad rows',len(set(badidx[:,0].tolist())) if len(badidx) else 0)
if len(badidx):
    i=badidx[0][0]; print('row',i,'ks',ks[i],'->',k2[i]); print('rw',rw[i],'->',rw2[i])
