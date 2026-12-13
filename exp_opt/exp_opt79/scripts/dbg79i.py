import sys,torch
sys.path[:0]=['../exp_opt79/scripts','../exp_opt77/scripts']
import numpy as np
from e8lib77 import q_e8, DEV
from packed79 import q_e8_fast
from sphere79 import LeaderCoder, dp_tables79, pack4_79, unpack4_79, bisect_clip79, sigma3, _po_qo
coder=LeaderCoder(17)
counts=np.array([1]+[240*sigma3(k) for k in range(1,18)],dtype=np.int64)
tab=dp_tables79(counts); po,qo=_po_qo(tab); C2=tab['C2']; cum4=tab['cum4']
g=torch.Generator(device='cuda').manual_seed(9)
M,N=256,512; nb=N//8
U=torch.randn(M,N,generator=g,device=DEV)*2.0
Vp=bisect_clip79(U.reshape(M,-1,4,8),1.0,17).reshape(M,N)
def exact_rank(kk,rr):
    s01=int(kk[0]+kk[1]); s23=int(kk[2]+kk[3]); K=int(kk.sum())
    if K>17: return 1<<64
    i01=int(po[kk[0],s01])+int(rr[0])*int(tab['C1'][kk[1]])+int(rr[1])
    i23=int(po[kk[2],s23])+int(rr[2])*int(tab['C1'][kk[3]])+int(rr[3])
    return cum4[K]+int(qo[s01,K])+i01*int(C2[s23])+i23
ks_np,rw_np=coder.encode(Vp.reshape(-1,8).cpu().numpy())
ks=ks_np.reshape(M,nb); rw=rw_np.reshape(M,nb)
Ksum=ks.reshape(M,-1,4).sum(-1)
idx17=np.argwhere(Ksum==17)
over=[(int(mi),int(gi)) for (mi,gi) in idx17 if exact_rank(ks[mi,gi*4:(gi+1)*4],rw[mi,gi*4:(gi+1)*4])>=(1<<64)]
print('K17 groups',len(idx17),'over',len(over),'total groups',M*(nb//4))
alphas=[0.97,0.92,0.87,0.80,0.70]
O=len(over)
Vb=torch.stack([Vp[int(mi),int(gi)*32:int(gi)*32+32] for mi,gi in over]).reshape(O,4,8)
candV=torch.stack([q_e8_fast(Vb*a) for a in alphas])
cand_k=[]; cand_r=[]
for ai in range(len(alphas)):
    kk_c,rr_c=coder.encode(candV[ai].reshape(-1,8).cpu().numpy())
    cand_k.append(kk_c.reshape(O,4)); cand_r.append(rr_c.reshape(O,4))
cand_k=np.stack(cand_k); cand_r=np.stack(cand_r)
dist=((candV-Vb.unsqueeze(0))**2).sum(-1).cpu().numpy()
print('cand dist stats: alpha0.97 mean',dist[0].mean(),'alpha0.70 mean',dist[-1].mean())
nfit=0; nfallback=0
Vp_blocks=Vp.reshape(-1,8).clone()
for oi,(mi,gi) in enumerate(over):
    kk0=ks[mi,gi*4:(gi+1)*4].copy(); rr0=rw[mi,gi*4:(gi+1)*4].copy()
    best=None
    for b in range(4):
        for ai in range(len(alphas)):
            kk1=kk0.copy(); rr1=rr0.copy()
            kk1[b]=cand_k[ai,oi,b]; rr1[b]=cand_r[ai,oi,b]
            if exact_rank(kk1,rr1)<(1<<64):
                d=float(dist[ai,oi,b])
                if best is None or d<best[0]: best=(d,ai,b)
    if best is None:
        nfallback+=1
        for b in range(4): Vp_blocks[(mi*(nb//4)+gi)*4+b]=candV[len(alphas)-1,oi,b]
    else:
        nfit+=1; _d,ai,b=best
        Vp_blocks[(mi*(nb//4)+gi)*4+b]=candV[ai,oi,b]
Vp2=Vp_blocks.reshape(M,N)
print('fit',nfit,'fallback',nfallback)
print('distortion sq sum orig vs repaired:',float(((Vp2-Vp)**2).sum()),'signal',float((Vp**2).sum()))
