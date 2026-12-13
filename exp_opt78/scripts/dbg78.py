import sys,torch
sys.path[:0]=['../exp_opt78/scripts','../exp_opt77/scripts']
import numpy as np
from e8lib77 import q_e8, DEV
from packed78 import _shrink_to_k
torch.manual_seed(0)
M=512; G=4
t=torch.randn(M,G,8,device=DEV)*2.2
v=q_e8(t)
print('initial k per block max',float(((v**2).sum(-1)/2).max()),'group sum max',float(((v**2).sum(-1)/2).sum(1).max()))
# projection loop replicated
targets=t.clone(); Vs=torch.stack([_shrink_to_k(targets[:,gi,:],torch.full((M,),9.0,device=DEV)) for gi in range(G)],dim=1)
for it in range(12):
    ks=(Vs**2).sum(-1)/2.0; gsum=ks.sum(1); bad=gsum>16
    print('iter',it,'bad',int(bad.sum()),'gsum max',float(gsum.max()))
    if not bool(bad.any()): break
    rho=torch.sqrt(torch.clamp(32.0/((Vs**2).sum(dim=(-1,-2))).clamp_min(1e-30),max=1.0))*0.999
    rho=torch.where(bad,rho,torch.ones_like(rho))
    if it>0: rho=torch.where(bad,rho*0.96,rho)
    tgt=targets*rho.view(-1,1,1)
    Vs=torch.stack([_shrink_to_k(tgt[:,gi,:],torch.full((M,),9.0,device=DEV)) for gi in range(G)],dim=1)
print('final gsum max',float(((Vs**2).sum(-1)/2).sum(1).max()),'kblock max',float(((Vs**2).sum(-1)/2).max()))
