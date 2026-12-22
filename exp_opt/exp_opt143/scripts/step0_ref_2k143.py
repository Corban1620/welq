import os,sys,time
sys.path[:0]=['.','exp_opt/exp_opt143/scripts']
import numpy as np, torch
from pathlib import Path
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
import common143 as C
ids0=[int(x) for x in np.load('/tmp/opencode/ref_q4_143.npz')['ids']]
ids=(ids0*((2048//len(ids0))+1))[:2048]
md=str(resolve_model_dir(C.V127))
eng=Qwen4Engine(str(C.V127),max_ctx=4096,kv_dtype='bf16',verbose=False,model_dir=md,engram_offload='nvme')
eng.reset_state(); eng.capture_graph(); eng.reset_state()
t0=time.perf_counter(); eng.prefill_chunked(ids,chunk_size=256); torch.cuda.synchronize(); tp=time.perf_counter()-t0
lp=eng.logits.float().cpu().numpy().copy()
cur=int(eng.get_argmax()); toks=[]; steps=np.empty((128,eng.V),dtype=np.float32)
for i in range(128):
    toks.append(cur); eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
    steps[i]=eng.logits.float().cpu().numpy(); cur=int(eng.get_argmax())
np.savez(C.WORK/'ref_q4_2k143.npz', ids=np.array(ids,dtype=np.int64), logits_pre=lp,
         tokens=np.array(toks,dtype=np.int64), prefill_s=tp)
np.save(C.WORK/'ref_q4_2k143_steps.npy', steps)
rec=dict(kind='ref_q4_2k_143', n=len(ids), prefill_s=round(tp,3), tok_s=round(len(ids)/tp,1),
         tokens=toks[:16])
C.append(C.RES/'step0_ref_2k143.jsonl', rec); print('saved',flush=True)
