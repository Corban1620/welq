import sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
e=Qwen4Engine(ROOT/'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125',verbose=False); ext=e.ext; dev=e.device; sg=e.signs; gdn=e.layers[0]
def bench(fn,n=200):
 for _ in range(30): fn()
 torch.cuda.synchronize(); st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
 st.record()
 for _ in range(n): fn()
 en.record(); torch.cuda.synchronize(); return st.elapsed_time(en)*1000/n
x=torch.randn(2048,device=dev); qkv=gdn['qkv']; z=gdn['z']; M0,M1=8192,4096; sk=16
p0=torch.empty(M0*sk,device=dev); p1=torch.empty(M1*sk,device=dev); y0=torch.empty(M0,device=dev); y1=torch.empty(M1,device=dev)
def w8(): ext.dense_multi2(qkv['packed'],qkv['su'],x,qkv['sv'],sg[8192],y0,p0,M0,z['packed'],z['su'],z['sv'],sg[4096],y1,p1,M1,2048,sk,e.lut10,e.tb_mode)
def wsl(): ext.dense_multi2_slut(qkv['packed'],qkv['su'],x,qkv['sv'],sg[8192],y0,p0,M0,z['packed'],z['su'],z['sv'],sg[4096],y1,p1,M1,2048,sk,e.lut10,e.tb_mode)
q0=torch.empty_like(p0); q1=torch.empty_like(p1)
ext.dense_multi2(qkv['packed'],qkv['su'],x,qkv['sv'],sg[8192],y0,q0,M0,z['packed'],z['su'],z['sv'],sg[4096],y1,q1,M1,2048,sk,e.lut10,e.tb_mode)
wsl(); torch.cuda.synchronize()
print('diff',float((p0-q0).abs().max()),float((p1-q1).abs().max()))
print('w8',round(bench(w8),2),'slut',round(bench(wsl),2))
