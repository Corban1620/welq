import os,sys,time,json,torch
ROOT='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3'
sys.path[:0]=[ROOT,ROOT+'/exp_opt/exp_opt115/work/pydeps']
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_verify import Qwen4Verify
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps
_ensure_tokenizer_deps(); md=resolve_model_dir(None); tok=load_qwen4_tokenizer(md)
ids=[int(x) for x in tok.encode("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer:",add_special_tokens=False)]
eng=Qwen4Engine(ROOT+'/exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128',max_ctx=8192,kv_dtype='bf16',verbose=False,model_dir=str(md))
eng.reset_state(); eng.capture_graph(); eng.reset_state()
ver=Qwen4Verify(eng,3); ver.capture_graph(); eng.reset_state(); eng.prefill_chunked(ids,chunk_size=256)
# warm
tok0=int(eng.get_argmax())
ver.pre_step([tok0,1,2]); ver.graph.replay(); torch.cuda.synchronize()
# time graph
st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
for _ in range(3):
    ver.graph.replay()
torch.cuda.synchronize()
st.record()
for _ in range(8):
    ver.graph.replay()
en.record(); torch.cuda.synchronize()
print('graph ms',st.elapsed_time(en)/8,flush=True)
# time eager forward ops with events around chunks via cuda events recorded in stream outside? monkeypatch not needed; measure total eager
st.record()
for _ in range(2):
    ver.pre_step([tok0,1,2]); ver._forward_ops_m()
en.record(); torch.cuda.synchronize()
print('eager ms',st.elapsed_time(en)/2,flush=True)
# torch profiler on one graph replay? try
try:
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        ver.graph.replay(); torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=25))
except Exception as e: print('prof err',e)
