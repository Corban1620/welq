import sys,os,torch,time
sys.path[:0]=['../exp_opt79/scripts','../exp_opt77/scripts']
import numpy as np
from e8lib77 import q_e8, DEV
from sphere79 import LeaderCoder, dp_tables79, pack4_79, unpack4_79, sigma3
t0=time.time()
coder=LeaderCoder(17)
print('leaders init sec',round(time.time()-t0,1),'stored',coder.stored_bytes(),'total points',coder.total_points)
# random E8 points via CS decoder at various scales, keep k<=17
g=torch.Generator(device='cuda').manual_seed(3)
pts=[]
for scale in [0.7,1.0,1.4,1.9,2.6]:
    x=torch.randn(40000,8,generator=g,device=DEV)*scale
    v=q_e8(x); k=((v**2).sum(1)/2).round()
    pts.append(v[k<=17])
V=torch.cat(pts).cpu().numpy()
print('test points',V.shape)
t0=time.time(); ks,rw=coder.encode(V); print('encode sec',round(time.time()-t0,1))
t0=time.time(); V2=coder.decode(ks,rw); print('decode sec',round(time.time()-t0,1))
print('roundtrip maxd',float(np.abs(V2-V).max()),'exact frac',float((V2==V).all(1).mean()))
# pack4 roundtrip on random valid tuples
counts=np.array([1]+[240*sigma3(k) for k in range(1,18)],dtype=np.int64)
tab=dp_tables79(counts)
print('cum4[18] (sum<=17) bits',tab['cum4'][18].bit_length(),'<64:',tab['cum4'][18]<(1<<64))
rng=np.random.default_rng(0)
G=200000
ks_r=rng.integers(0,18,size=(G,4))
# enforce sum<=17 by rejection resample rows (simple loop fix: scale down)
s=ks_r.sum(1)
bad=s>17
while bad.any():
    ks_r[bad]=rng.integers(0,18,size=(int(bad.sum()),4)); s=ks_r.sum(1); bad=s>17
ranks_w=np.stack([rng.integers(0,counts[ks_r[:,i]]) for i in range(4)],axis=1)
u=pack4_79(ranks_w,ks_r,tab)
rw2,k2=unpack4_79(u,tab)
print('pack4 roundtrip ok:',bool((rw2==ranks_w).all() and (k2==ks_r).all()),'max u bits',int(u.max()).bit_length())
