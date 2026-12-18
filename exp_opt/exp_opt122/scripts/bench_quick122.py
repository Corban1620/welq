import sys, time, torch, gc
from welq.engine.qwen4_engine import Qwen4Engine, V121
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from packed118 import BASE
import json
OUT='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt122/results/step2_speed_quick122.jsonl'
tok=load_qwen4_tokenizer(BASE)
text=("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: "
      "William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ") * 400
ids_all=tok.encode(text, add_special_tokens=False)
print('ids available',len(ids_all),flush=True)
t0=time.time(); eng=Qwen4Engine(V121,verbose=False); load_s=time.time()-t0
eng.reset_state(); eng.capture_graph(); eng.reset_state()
print('load',round(load_s,2),'maxmem',round(torch.cuda.max_memory_allocated()/2**30,3),flush=True)
for ctx in (128,2048):
    eng.reset_state()
    prompt=ids_all[:ctx]
    ts=time.time()
    for tid in prompt:
        eng.run_token(tid,use_graph=True,sync=True)
    prefill_s=time.time()-ts
    # warmup 8 tokens
    for _ in range(8):
        cur=eng.get_argmax(); eng.run_token(cur,use_graph=True,sync=True)
    # timed 128
    n=128; ts=time.time(); st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True); gpu_ms=0.0; pre_sum=0.0; sync_sum=0.0
    for _ in range(n):
        cur=eng.get_argmax()
        ts0=time.perf_counter(); eng.pre_step(cur); t1=time.perf_counter()
        st.record(); eng.graph.replay(); en.record(); torch.cuda.synchronize(); t2=time.perf_counter()
        gpu_ms += st.elapsed_time(en)
        pre_sum+=(t1-ts0)*1e6; sync_sum+=(t2-t1)*1e6
    wall=time.time()-ts
    peak=torch.cuda.max_memory_allocated()/2**30
    rec=dict(kind='step2_speed_quick122',ctx=ctx,tokens=n,prefill_tokens=ctx,prefill_s=round(prefill_s,3),
             wall_s=round(wall,3),wall_tok_s=round(n/wall,3),gpu_ms_per_tok=round(gpu_ms/n,3),
             gpu_tok_s=round(1000*n/gpu_ms,3),peak_vram_gib=round(peak,3),load_s=round(load_s,2),
             pre_us=round(pre_sum/n,2),sync_plus_after_us=round(sync_sum/n,2))
    print(json.dumps(rec,sort_keys=True),flush=True)
    with open(OUT,'a') as f: f.write(json.dumps(rec,sort_keys=True)+'\n')
