import sys,torch
sys.path[:0]=['../exp_opt77/scripts']
import numpy as np
from e8lib77 import q_e8, E8RankIndex, DEV
d=torch.load('../exp_opt77/work/E8_LUT.pt',weights_only=False)
LUTg=d['pts'].to(DEV); index=E8RankIndex(LUTg)
g=torch.Generator(device='cuda').manual_seed(777)
X=torch.randn(2000,32,generator=g,device=DEV).reshape(-1,4,8)
v=q_e8(X/1.0)
ranks,found=index.lookup(v)
rec=LUTg[torch.from_numpy(ranks).to(DEV).long()]
print('stage0 corr',float((X.reshape(-1)*v.reshape(-1)).mean()),'rec==v found',float((rec[torch.from_numpy(found).to(DEV)]-v[torch.from_numpy(found).to(DEV)]).abs().max()))
# boolean indexing semantics test
A=torch.arange(2*3*4).reshape(2,3,4).float()
m=np.zeros((2,3),dtype=bool); m[0,1]=True; m[1,2]=True
print('A[m_np] shape',A[m].shape,'vals',A[m])
mt=torch.from_numpy(m).to(DEV) if False else torch.tensor(m)
print('A[m_torch] shape',A[mt].shape,'vals',A[mt])
B=A.clone(); B[mt]=B[mt]*10
print('after B[mt]*=10:\n',B)
