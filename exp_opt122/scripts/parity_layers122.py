import sys, time, torch, gc, numpy as np
from welq.engine.qwen4_engine import Qwen4Engine, V121
from qwen4_ref122 import RefRunner, load_config

prompt=[100,200,300,400]
e=Qwen4Engine(V121,verbose=False)
e.debug_hidden=[torch.empty(8192,dtype=torch.float32,device='cuda') for _ in range(40)]
e.reset_state()
for t in prompt:
    e.reset_state() if False else None
    # For layerwise at final position, easier run full prompt eager and capture only last token h each layer:
# Need debug copy overwritten per token; store only after last token: run first 3 tokens with debug_hidden None
e.debug_hidden=None; e.reset_state()
for t in prompt[:-1]: e.run_token(t,use_graph=False,sync=True)
e.debug_hidden=[torch.empty(8192,dtype=torch.float32,device='cuda') for _ in range(40)]
e.run_token(prompt[-1],use_graph=False,sync=True)
eng_h=[d.cpu() for d in e.debug_hidden]; eng_logits=e.logits.detach().float().cpu(); print('engine done',flush=True)
del e; gc.collect(); torch.cuda.empty_cache()
cfg=load_config(); rl=RefRunner(cfg,V121,dtype=torch.float32)
hs=rl.forward_hidden_layers(torch.tensor([prompt]))
print('ref done',flush=True)
def cmp(a,b,n):
 a=a.float().reshape(-1); b=b.float().reshape(-1); cos=float((a@b)/(a.norm()*b.norm()+1e-30)); rel=float((a-b).norm()/(b.norm()+1e-30)); mx=float((a-b).abs().max()); print(n,'cos',round(cos,8),'rel',round(rel,6),'max',round(mx,5),'norms',round(float(a.norm()),3),round(float(b.norm()),3),flush=True)
for L in range(40):
 if L<6 or L%4==3 or L>=38: cmp(eng_h[L], hs[L][0,3], f'L{L}')
# final mixer not computed in forward_hidden_layers; compare logits later via forward_hidden
PY
