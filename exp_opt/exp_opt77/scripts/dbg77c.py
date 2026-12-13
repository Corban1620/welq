import sys,os,torch,time
sys.path[:0]=['../exp_opt77/scripts']
import numpy as np
from e8lib77 import q_e8, E8RankIndex, DEV
d=torch.load('../exp_opt77/work/E8_LUT.pt',weights_only=False)
LUT=d['pts'].to(DEV); print('LUT',LUT.shape,LUT.dtype)
index=E8RankIndex(LUT)
g=torch.Generator(device='cuda').manual_seed(777)
X=torch.randn(20000,32,generator=g,device=DEV).reshape(-1,4,8)
Delta=1.0
v=q_e8(X/Delta)
ranks,found=index.lookup(v)
print('found frac',found.mean(),'rank max',ranks.max(),'rank mean',ranks.mean())
w=np.clip(np.ceil(np.log2(ranks.astype(np.float64)+1)),0,19)
print('width sums mean',w.sum(1).mean(),'width max',w.max(),'frac sum>58',(w.sum(1)>58).mean())
# check lookup correctness: LUT[ranks[found]] == v[found]?
rec=LUT[torch.from_numpy(ranks).to(DEV)]
print('rec vs v (found) maxd',float((rec-torch.from_numpy(found).to(DEV).unsqueeze(-1).expand_as(rec)*0+v*torch.from_numpy(found).to(DEV).unsqueeze(-1)) .abs().max()) if False else float((rec[torch.from_numpy(found).to(DEV)]-v[torch.from_numpy(found).to(DEV)]).abs().max()))
print('mse unclamped (found only approx)',float(((X-v*Delta)**2).mean()))
