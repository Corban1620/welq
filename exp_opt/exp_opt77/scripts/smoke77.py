import sys,os,torch,time
sys.path[:0]=['../exp_opt77/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import numpy as np
from e8lib77 import enumerate_e8, shell_counts, q_e8, E8RankIndex, DEV
t0=time.time()
pts,n2=enumerate_e8(18.0)
print('enum18 n',pts.shape,'sec',round(time.time()-t0,1))
h=shell_counts(12)
cum=np.cumsum([1]+h[1:10])
print('formula cum to norm2=18:',int(sum(h[:10])),'enum count',len(n2))
print('enum norm2 max',n2.max(),'counts per shell match:',[int((n2==2*k).sum())==h[k] for k in range(10)])
pts12=pts[:65536] if len(n2)>=65536 else pts
idx=E8RankIndex(pts)
# brute-force check of q_e8 on random points vs nearest in full enumerated set (norm2<=18)
g=torch.Generator().manual_seed(7)
x=torch.randn(2048,8,generator=g).to(DEV)*1.3
q=q_e8(x)
bests=[]; bds=[]
for i0 in range(0,len(x),64):
    xb=x[i0:i0+64]
    d=((xb.unsqueeze(1)-pts.unsqueeze(0))**2).sum(-1)
    bi=d.argmin(1); bests.append(bi); bds.append(d.gather(1,bi.unsqueeze(1)).squeeze(1))
best=torch.cat(bests); bd=torch.cat(bds)
dq=((x-q)**2).sum(-1)
print('q_e8 vs brute: max dist diff',float((dq-bd).abs().max()),'mean diff',float((dq-bd).mean()),'frac worse>1e-6',float((dq>bd+1e-6).float().mean()))
r,found=idx.lookup(q)
print('rank lookup found frac',float(found.mean()),'rank err vs brute best',int((r!=best.cpu().numpy()).sum()),'/',len(r))
