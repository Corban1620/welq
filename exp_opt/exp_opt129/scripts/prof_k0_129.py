import os,sys,time,torch
ROOT='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3'
sys.path[:0]=[ROOT,ROOT+'/exp_opt/exp_opt115/work/pydeps']
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps
_ensure_tokenizer_deps(); md=resolve_model_dir(None); tok=load_qwen4_tokenizer(md)
ids=[int(x) for x in tok.encode("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer:",add_special_tokens=False)]
eng=Qwen4Engine(ROOT+'/exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128',max_ctx=8192,kv_dtype='bf16',verbose=False,model_dir=str(md))
eng.reset_state(); eng.capture_graph(); eng.reset_state(); eng.prefill_chunked(ids,chunk_size=256)
cur=int(eng.get_argmax())
for _ in range(4): eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize(); cur=int(eng.get_argmax())
st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True); st.record()
for _ in range(16): eng.graph.replay()
en.record(); torch.cuda.synchronize(); print('k0 graph ms',st.elapsed_time(en)/16,flush=True)
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
    eng.graph.replay(); torch.cuda.synchronize()
print(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=22))
