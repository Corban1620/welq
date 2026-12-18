import sys, time, json, torch
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt115/work/pydeps'),str(ROOT/'exp_opt/exp_opt118/scripts'),str(ROOT/'exp_opt/exp_opt119/scripts'),str(ROOT/'exp_opt/exp_opt122/scripts')]
from welq.engine.qwen4_engine import Qwen4Engine,V121
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from packed118 import BASE
from torch.profiler import profile, ProfilerActivity
tok=load_qwen4_tokenizer(BASE)
text=("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ")*400
ids=tok.encode(text,add_special_tokens=False)
e=Qwen4Engine(V121,verbose=False); e.reset_state(); e.capture_graph(); e.reset_state()
def run_profile(ctx):
    e.reset_state(); ts=time.perf_counter()
    for tid in ids[:ctx]: e.run_token(tid,use_graph=True,sync=True)
    print('ctx',ctx,'prefill',round(time.perf_counter()-ts,2),flush=True)
    for _ in range(4): cur=e.get_argmax(); e.run_token(cur,use_graph=True,sync=True)
    cur=e.get_argmax(); e.pre_step(cur)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        e.graph.replay(); torch.cuda.synchronize()
    evs=[]
    for ev in prof.key_averages():
        t=ev.self_device_time_total
        if t>0: evs.append((t/1000.0, ev.key))
    evs.sort(reverse=True)
    print('--- ctx',ctx,'total kernel ms',round(sum(t for t,_ in evs),3))
    for t,n in evs[:50]: print(f'{t:9.4f} ms  {n}')
    return evs
for ctx in (128,2048):
    evs=run_profile(ctx)
