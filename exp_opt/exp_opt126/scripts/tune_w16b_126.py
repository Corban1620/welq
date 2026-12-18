import sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
e=Qwen4Engine(ROOT/'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125',verbose=False); ext=e.ext; dev=e.device; sg=e.signs; gdn=e.layers[0]; qsa=next(l for l in e.layers if l['type']=='qsa')
def bench(fn,n=100):
 for _ in range(20): fn()
 torch.cuda.synchronize(); st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
 st.record()
 for _ in range(n): fn()
 en.record(); torch.cuda.synchronize(); return st.elapsed_time(en)*1000/n
x2048=torch.randn(2048,device=dev); qkv=gdn['qkv']; z=gdn['z']; M0,M1=8192,4096; sk=16
p0=torch.empty(M0*sk,device=dev); p1=torch.empty(M1*sk,device=dev); y0=torch.empty(M0,device=dev); y1=torch.empty(M1,device=dev)
def w8():
 ext.dense_multi2(qkv['packed'],qkv['su'],x2048,qkv['sv'],sg[8192],y0,p0,M0,z['packed'],z['su'],z['sv'],sg[4096],y1,p1,M1,2048,sk,e.lut10,e.tb_mode)
ext.dense_multi2(qkv['packed'],qkv['su'],x2048,qkv['sv'],sg[8192],y0,p0,M0,z['packed'],z['su'],z['sv'],sg[4096],y1,p1,M1,2048,sk,e.lut10,e.tb_mode)
def w16():
 ext.dense_multi2_w16(qkv['packed'],qkv['su'],x2048,qkv['sv'],sg[8192],y0,p0,M0,z['packed'],z['su'],z['sv'],sg[4096],y1,p1,M1,2048,sk,e.lut10,e.tb_mode)
# correctness
q0=torch.empty_like(y0); q1=torch.empty_like(y1); ext.dense_multi2_w16(qkv['packed'],qkv['su'],x2048,qkv['sv'],sg[8192],q0,p0,M0,z['packed'],z['su'],z['sv'],sg[4096],q1,p1,M1,2048,sk,e.lut10,e.tb_mode)
ext.dense_multi2(qkv['packed'],qkv['su'],x2048,qkv['sv'],sg[8192],y0,p0,M0,z['packed'],z['su'],z['sv'],sg[4096],y1,p1,M1,2048,sk,e.lut10,e.tb_mode)
torch.cuda.synchronize()
# need separate partials for compare
p0a=torch.empty_like(p0); p1a=torch.empty_like(p1); ext.dense_multi2(qkv['packed'],qkv['su'],x2048,qkv['sv'],sg[8192],y0,p0a,M0,z['packed'],z['su'],z['sv'],sg[4096],y1,p1a,M1,2048,sk,e.lut10,e.tb_mode)
p0b=torch.empty_like(p0); p1b=torch.empty_like(p1); ext.dense_multi2_w16(qkv['packed'],qkv['su'],x2048,qkv['sv'],sg[8192],y0,p0b,M0,z['packed'],z['su'],z['sv'],sg[4096],y1,p1b,M1,2048,sk,e.lut10,e.tb_mode)
torch.cuda.synchronize()
print('diff p0',float((p0a-p0b).abs().max()),'p1',float((p1a-p1b).abs().max()))
print('qkv/z w8',round(bench(w8),2),'w16',round(bench(w16),2))
# also epilogue included
def w8e():
 w8(); ext.dense_epi2(p0,qkv['su'],sg[8192],y0,M0,sk,p1,z['su'],sg[4096],y1,M1,sk)
def w16e():
 w16(); ext.dense_epi2(p0,qkv['su'],sg[8192],y0,M0,sk,p1,z['su'],sg[4096],y1,M1,sk)
print('incl epi w8',round(bench(w8e),2),'w16',round(bench(w16e),2))
