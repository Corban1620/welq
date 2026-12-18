import os,sys,math,torch
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt122/scripts')]
from test_kernels122 import get_ext,DEV
ext=get_ext(); g=torch.Generator(device='cpu').manual_seed(7)
# replicate RNG consumption of test_qsa122 up to qidx2/gkeys creation? easier import test? no main; replicate all random draws count?
# Instead load test setup calls from test_qsa122 by executing its code? Let's just use fresh random qidx/gkeys and compare kernel select set vs torch topk on kernel scores.
qidx=torch.randn(4,128,generator=g).to(DEV); G=515; maxg=600
gkeys=torch.randn(maxg,128,generator=g).to(DEV)
scores=torch.empty(4096,device=DEV); sel=torch.empty(2051,dtype=torch.int32,device=DEV)
pos=torch.tensor([2059],dtype=torch.int32,device=DEV)
ext.qsa_scores(qidx,gkeys,scores,pos,maxg) if hasattr(ext,'qsa_scores') else None
ext.qsa_select(qidx,gkeys,scores,pos,sel,maxg)
sc=scores[:G].cpu().float()
top=torch.topk(sc,512).indices.tolist()
set_ref=set()
for gg in top: set_ref.add(gg*4) # token base
set_eng={int(x) for x in sel[:2048].cpu().tolist() if int(x)%4==0}
print('set equal',set_ref==set_eng,'onlyref',sorted(set_ref-set_eng)[:20],'onlyeng',sorted(set_eng-set_ref)[:20])
if set_ref!=set_eng:
    diff=sorted(set_ref-set_eng)[0]//4; diff2=sorted(set_eng-set_ref)[0]//4
    print('diff groups',diff,diff2,'scores',float(sc[diff]),float(sc[diff2]))
    vals,ids=torch.sort(sc,descending=True)
    print('rank around 511:', [(int(ids[i]),float(vals[i])) for i in range(505,516)])
    print('gid positions diff ranks',[int((ids==diff).nonzero()[0]),int((ids==diff2).nonzero()[0])])
