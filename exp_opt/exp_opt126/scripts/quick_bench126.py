import sys,time,json,statistics,argparse
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
from welq.eval.qwen4_chat import load_qwen4_tokenizer
ap=argparse.ArgumentParser(); ap.add_argument('--ckpt',default='v125'); ap.add_argument('--ctxs',default='128,2048'); args=ap.parse_args()
V125=ROOT/'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'
V121=ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'
CKPT=V125 if args.ckpt=='v125' else V121
CTXS=[int(x) for x in args.ctxs.split(',')]
BASE=next((ROOT/'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
TEXT=("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ")*400
tok=load_qwen4_tokenizer(BASE); ids=tok.encode(TEXT,add_special_tokens=False)
t0=time.time(); eng=Qwen4Engine(CKPT,verbose=False); print('load',round(time.time()-t0,2),flush=True)
eng.reset_state(); eng.capture_graph(); eng.reset_state()
for ctx in CTXS:
 eng.reset_state()
 for tid in ids[:ctx]: eng.run_token(tid,use_graph=True,sync=True)
 for _ in range(8): eng.run_token(eng.get_argmax(),use_graph=True,sync=True)
 st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
 n=128; t0=time.time(); gpu=0.; pre=0.
 for _ in range(n):
  cur=eng.get_argmax(); a=time.perf_counter(); eng.pre_step(cur); b=time.perf_counter(); pre+=(b-a)*1e6
  st.record(); eng.graph.replay(); en.record(); torch.cuda.synchronize(); gpu+=st.elapsed_time(en)
 wall=time.time()-t0
 print('ctx',ctx,'wall_tok_s',round(n/wall,3),'gpu_ms',round(gpu/n,4),'gpu_tok_s',round(1000*n/gpu,2),'pre_us',round(pre/n,2),flush=True)
# pre_step isolated breakdown
eng.reset_state()
rows=[]; pv=[]
for i in range(200):
 a=time.perf_counter(); eng.pre_step(1+i%100); b=time.perf_counter(); rows.append((b-a)*1e6)
print('pre isolated med',round(statistics.median(rows),2),'mean',round(statistics.mean(rows),2),'p90',round(sorted(rows)[180],2))
