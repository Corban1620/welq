import time, torch, numpy as np
from welq.engine.qwen4_engine import Qwen4Engine, V121
e=Qwen4Engine(V121,verbose=False)
e.capture_graph(); e.reset_state()
prompt=[100,200,300,400]
for t in prompt: e.run_token(t,use_graph=True,sync=True)
# time components: pre_step, graph gpu via events, sync+read
N=32
# warm pages? run prestep loop
tpre=0; tcopy=0; tgpu=0; tsync=0
st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
tok=e.get_argmax()
for i in range(N):
 t0=time.perf_counter(); e.pre_step(tok); t1=time.perf_counter()
 st.record(); e.graph.replay(); en.record(); t2=time.perf_counter()
 torch.cuda.synchronize(); t3=time.perf_counter()
 el=st.elapsed_time(en); tgpu+=el; tpre+=(t1-t0)*1e3; tsync+=(t3-t2)*1e3
 tok=int(e.argmax_out.item())
print('per tok: pre_step ms',round(tpre/N,3),'gpu graph ms',round(tgpu/N,3),'sync+read ms',round(tsync/N,3),'tok/s gpu',round(1000/(tgpu/N),1),'tok/s wall',round(N/(time.perf_counter()-0),1) if False else '')
print('argmax seq sample',[int(e.argmax_out.item())])
# time eager full_forward ops gpu? launch loop via events around single eager forward (includes python? events only gpu)
e.reset_state(); e.run_token(100,use_graph=False,sync=True)
st.record(); e._forward_ops(); en.record(); torch.cuda.synchronize(); print('eager gpu ms',st.elapsed_time(en))
# component micro tests: run graph subset? measure kernels individually maybe later
# vram
print('vram alloc',torch.cuda.memory_allocated()/2**30,'peak',torch.cuda.max_memory_allocated()/2**30)
