import sys,torch
sys.path[:0]=['../exp_opt79/scripts','../exp_opt77/scripts']
import numpy as np
from e8lib77 import q_e8, DEV
from sphere79 import LeaderCoder, dp_tables79, pack4_79, unpack4_79, bisect_clip79, sigma3
coder=LeaderCoder(17)
counts=np.array([1]+[240*sigma3(k) for k in range(1,18)],dtype=np.int64)
tab=dp_tables79(counts)
rng=np.random.default_rng(0)
# pack4 roundtrip random valid tuples sum<=16
G=50000
ks=rng.integers(0,18,size=(G,4))
bad=ks.sum(1)>16
while bad.any():
    ks[bad]=rng.integers(0,18,size=(int(bad.sum()),4)); bad=ks.sum(1)>16
rw=np.stack([rng.integers(0,counts[ks[:,i]]) for i in range(4)],axis=1)
u=pack4_79(rw,ks,tab)
rw2,k2=unpack4_79(u,tab)
print('pack4 sum<=16 roundtrip ok:',bool((rw2==rw).all() and (k2==ks).all()),'mismatch',int((rw2!=rw).sum()))
badidx=np.argwhere(rw2!=rw)
if len(badidx):
    i=badidx[0][0]; print('first bad row',i,'ks',ks[i],'rw',rw[i],'->',k2[i],rw2[i],'u',int(u[i]))
# leader roundtrip on bisect-clipped points
g=torch.Generator(device='cuda').manual_seed(5)
X=torch.randn(5000,32,generator=g,device=DEV).reshape(-1,4,8)
v=bisect_clip79(X,0.9906,17)
Vn=v.cpu().numpy().reshape(-1,8)
ksv,rwv=coder.encode(Vn); V2=coder.decode(ksv,rwv)
print('leader roundtrip on clipped: exact frac',float((V2==Vn).all(1).mean()),'maxd',float(np.abs(V2-Vn).max()))
bad=np.where(~(V2==Vn).all(1))[0]
if len(bad):
    i=bad[0]; print('bad point',Vn[i],'->',V2[i],'k,rw',ksv[i],rwv[i])
