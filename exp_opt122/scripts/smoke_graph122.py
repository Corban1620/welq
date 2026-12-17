import time, torch, gc, numpy as np
from welq.engine.qwen4_engine import Qwen4Engine, V121
e=Qwen4Engine(V121,verbose=False)
prompt=[100,200,300,400]
# eager
e.reset_state()
for t in prompt[:-1]: e.run_token(t,use_graph=False,sync=True)
e.run_token(prompt[-1],use_graph=False,sync=True)
lg_e=e.logits.detach().clone().cpu(); tok_e=e.get_argmax(); h_e=e.h.detach().clone().cpu()
# graph capture
t0=time.time(); e.capture_graph(); print('capture s',round(time.time()-t0,2),flush=True)
e.reset_state()
for t in prompt[:-1]: e.run_token(t,use_graph=True,sync=True)
e.run_token(prompt[-1],use_graph=True,sync=True)
lg_g=e.logits.detach().clone().cpu(); tok_g=e.get_argmax(); h_g=e.h.detach().clone().cpu()
def cmp(a,b,n):
 a=a.float().reshape(-1); b=b.float().reshape(-1); cos=float((a@b)/(a.norm()*b.norm())); rel=float((a-b).norm()/b.norm()); mx=float((a-b).abs().max()); print(n,'cos',cos,'rel',rel,'max',mx)
cmp(lg_g,lg_e,'graph-vs-eager logits'); cmp(h_g,h_e,'graph-vs-eager h'); print('tok',tok_e,tok_g,'max mem',torch.cuda.max_memory_allocated()/2**30)
# speed quick: graph replay 20 tokens
e.reset_state(); e.capture_graph() if e.graph is None else None
# note capture already done; reset state again after capture? capture doesn't execute
for t in prompt[:4]: e.run_token(t,use_graph=True,sync=True)
torch.cuda.synchronize(); t0=time.time()
for k in range(20):
 tok=e.get_argmax(); e.run_token(tok,use_graph=True,sync=True)
torch.cuda.synchronize(); print('20 tok wall',round(time.time()-t0,4),'tok/s',round(20/(time.time()-t0),2),flush=True)
# timing without host sync? measure graph+sync per token
t0=time.time()
for k in range(20):
 tok=e.get_argmax(); e.run_token(tok,use_graph=True,sync=True)
torch.cuda.synchronize(); dt=time.time()-t0; print('per tok ms',round(dt/20*1e3,3),flush=True)
