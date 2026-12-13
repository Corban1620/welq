import sys,torch
sys.path[:0]=['../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts']
import numpy as np
from packed79 import _score240, R241
from e8lib77 import q_e8, DEV
torch.manual_seed(0)
M=512
Eb=q_e8(torch.randn(M,8,device=DEV))
Gb=torch.randn(M,8,device=DEV)*0.1
A=torch.randn(8,8,device=DEV); Hbb=A@A.T+torch.eye(8,device=DEV)*0.5
k_budget=torch.full((M,),16.0,device=DEV)
v0=Eb.clone()
k_v0=((v0**2).sum(-1)/2).round()
v_best,k_best,dJ=_score240(Eb,Gb,Hbb,v0,k_v0,k_budget)
# brute over 241
cand=v0.unsqueeze(1)+R241.unsqueeze(0)  # [M,241,8]
dc=cand-Eb.unsqueeze(1)
dJ_brute=-2.0*(dc*Gb.unsqueeze(1)).sum(-1)+((dc@Hbb)*dc).sum(-1)
k_cand=((cand**2).sum(-1)/2).round()
dJ_brute=torch.where(k_cand<=k_budget[:,None],dJ_brute,torch.full_like(dJ_brute,float('inf')))
bi=dJ_brute.argmin(1)
print('argmin match frac',float((bi== (v_best-v0).argmax(1)).float().mean()) if False else float((((v_best-v0).unsqueeze(1)-R241.unsqueeze(0)).abs().sum(-1).argmin(1)==bi).float().mean()))
print('dJ match: score240 dJ vs brute at chosen:',float((dJ-dJ_brute.gather(1,bi.unsqueeze(1)).squeeze(1)).abs().max()))
print('frac brute dJ<0',float((dJ_brute.min(1).values<0).float().mean()),'frac score dJ<0',float((dJ<0).float().mean()))
print('k_best max',int(k_best.max()),'k_budget max',int(k_budget.max()))
