import time, torch
from welq.engine.qwen4_engine import Qwen4Engine, V121
e=Qwen4Engine(V121,verbose=False)
e.reset_state(); e.pre_step(100); e._forward_ops(); torch.cuda.synchronize()
# warm
for t in [200,300]: e.pre_step(t); e._forward_ops(); torch.cuda.synchronize()
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
 e.pre_step(400); e._forward_ops(); torch.cuda.synchronize()
print(prof.key_averages().table(sort_by='self_cuda_time_total', row_limit=40))
