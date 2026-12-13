import sys,torch
sys.path[:0]=['../exp_opt79/scripts','../exp_opt77/scripts','../exp_opt76/scripts']
import numpy as np
from e8lib77 import DEV
from sphere79 import LeaderCoder, dp_tables79, pack4_79, unpack4_79, bisect_clip79, sigma3, _po_qo
from packed79 import q_e8_fast
coder=LeaderCoder(17)
counts=np.array([1]+[240*sigma3(k) for k in range(1,18)],dtype=np.int64)
tab=dp_tables79(counts); po,qo=_po_qo(tab); C2=tab['C2']; cum4=tab['cum4']
M,N=256,512; nb=N//8
g=torch.Generator(device='cuda').manual_seed(9)
U=torch.randn(M,N,generator=g,device=DEV)*2.0
Vp=bisect_clip79(U.reshape(M,-1,4,8),1.0,17).reshape(M,N)
for rep in range(25):
    ks_np,rw_np=coder.encode(Vp.reshape(-1,8).cpu().numpy())
    ks=ks_np.reshape(M,nb); rw=rw_np.reshape(M,nb)
    Ksum=ks.reshape(M,-1,4).sum(-1)
    idx17=np.argwhere(Ksum==17)
    over_rows=set()
    for (mi,gi) in idx17:
        kk=ks[mi,gi*4:(gi+1)*4]; rr=rw[mi,gi*4:(gi+1)*4]
        s01=int(kk[0]+kk[1]); s23=int(kk[2]+kk[3])
        i01=int(po[kk[0],s01])+int(rr[0])*int(tab['C1'][kk[1]])+int(rr[1])
        i23=int(po[kk[2],s23])+int(rr[2])*int(tab['C1'][kk[3]])+int(rr[3])
        within=int(qo[s01,17])+i01*int(C2[s23])+i23
        if cum4[17]+within>=(1<<64): over_rows.add((int(mi),int(gi)))
    print('rep',rep,'K17 groups',len(idx17),'over',len(over_rows))
    if not over_rows: break
    Vp2=Vp.clone()
    for (mi,gi) in over_rows:
        seg=Vp2[mi,gi*32:(gi+1)*32].reshape(4,8)*0.88
        Vp2[mi,gi*32:(gi+1)*32]=q_e8_fast(seg).reshape(32)
    Vp=Vp2
u=pack4_79(rw.reshape(-1,4),ks.reshape(-1,4),tab)
rw2,k2=unpack4_79(u,tab)
print('final roundtrip ok:',bool((rw2==rw.reshape(-1,4)).all() and (k2==ks.reshape(-1,4)).all()))
