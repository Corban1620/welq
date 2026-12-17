import sys, time, torch, gc, numpy as np
from welq.engine.qwen4_engine import Qwen4Engine, V121
from qwen4_ref122 import RefRunner, load_config, DEV

prompt=[100,200,300,400]
t0=time.time(); e=Qwen4Engine(V121,verbose=False); print('engine loaded',round(time.time()-t0,1),flush=True)
e.reset_state(); e.capture_graph(); e.reset_state()
for t in prompt:
    e.run_token(t,use_graph=True,sync=True)
lg_e=e.logits.detach().float().cpu().clone(); arg_e=e.get_argmax(); h_e=e.h.detach().float().cpu().clone()
print('engine done arg',arg_e,'logit norm',float(lg_e.norm()),'vram',torch.cuda.max_memory_allocated()/2**30,flush=True)
del e; gc.collect(); torch.cuda.empty_cache()
cfg=load_config()
rl=RefRunner(cfg, V121, dtype=torch.float32)
t0=time.time()
h_ref=rl.forward_hidden(torch.tensor([prompt]), return_last_h=False)
print('ref fwd done',round(time.time()-t0,1),'h shape',h_ref.shape,flush=True)
lgs=rl.logits_rows(h_ref, [[3]])
lg_r=lgs[0][0]
def cmp(a,b,n):
    a=a.float().reshape(-1); b=b.float().reshape(-1)
    cos=float((a@b)/(a.norm()*b.norm())); rel=float((a-b).norm()/b.norm()); mx=float((a-b).abs().max())
    print(n,'cos',cos,'rel',rel,'max',mx,'arg e/r',int(a.argmax()),int(b.argmax()))
cmp(lg_e,lg_r,'logits engine-vs-fp32ref')
# compare ref final hidden? skip
