import sys, time, os, gc
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt115/work/pydeps'),str(ROOT/'exp_opt/exp_opt118/scripts'),str(ROOT/'exp_opt/exp_opt119/scripts'),str(ROOT/'exp_opt/exp_opt122/scripts')]
import numpy as np, torch
from welq.engine.qwen4_engine import Qwen4Engine, V121
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from packed118 import BASE
import json
tok=load_qwen4_tokenizer(BASE)
text=("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ")*400
ids=tok.encode(text, add_special_tokens=False)
t0=time.time(); eng=Qwen4Engine(V121, verbose=False); print('load',round(time.time()-t0,2),flush=True)
eng.reset_state(); eng.capture_graph(); eng.reset_state()
print('mincore-ish? skip', flush=True)
for ctx in (128, 2048):
    eng.reset_state()
    ts=time.perf_counter()
    for tid in ids[:ctx]:
        cur=eng.get_argmax() if False else tid
        eng.pre_step(int(cur))
        eng.graph.replay()
    torch.cuda.synchronize()
    print('prefill', ctx, round(time.perf_counter()-ts,2), flush=True)
    # warmup 8
    for _ in range(8):
        cur=eng.get_argmax(); eng.pre_step(cur); eng.graph.replay()
    torch.cuda.synchronize()
    pre=[]; wall=[]; gpu=[]; ev0=torch.cuda.Event(True); ev1=torch.cuda.Event(True)
    for it in range(128):
        cur=eng.get_argmax()
        a=time.perf_counter(); eng.pre_step(cur); b=time.perf_counter()
        ev0.record(); eng.graph.replay(); ev1.record(); torch.cuda.synchronize(); c=time.perf_counter()
        d=time.perf_counter(); pre.append((b-a)*1e6); wall.append((c-a)*1e3); gpu.append(ev0.elapsed_time(ev1))
    pre=np.array(pre); wall=np.array(wall); gpu=np.array(gpu)
    print('ctx',ctx,'pre mean/med/p90/p99/max us',*[round(float(x),1) for x in (pre.mean(),np.median(pre),np.percentile(pre,90),np.percentile(pre,99),pre.max())],
          'wall mean ms',round(float(wall.mean()),3),'wall tok/s',round(1000/float(wall.mean()),2),
          'gpu mean ms',round(float(gpu.mean()),3),'gpu tok/s',round(1000/float(gpu.mean()),2),
          'pre>100us count',int((pre>100).sum()),flush=True)
    print('pre first10', [round(float(x),1) for x in pre[:10]], 'max idx', int(pre.argmax()), flush=True)
    # now pure pre_step microbenchmark without graph
    a=time.perf_counter()
    for it in range(1000):
        eng.pre_step(100+it)
    b=time.perf_counter(); print('pure pre_step avg us', round((b-a)*1e6/1000,2),flush=True)
