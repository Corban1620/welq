import sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
e=Qwen4Engine(ROOT/'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125',verbose=False); ext=e.ext; dev=e.device; sg=e.signs; gdn=e.layers[0]; qsa=next(l for l in e.layers if l['type']=='qsa')
def bench(fn,n=100):
 for _ in range(10): fn()
 torch.cuda.synchronize(); st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
 st.record()
 for _ in range(n): fn()
 en.record(); torch.cuda.synchronize(); return st.elapsed_time(en)*1000/n
x2048=torch.randn(2048,device=dev); x4096=torch.randn(4096,device=dev); x512=torch.randn(512,device=dev)
qkv=gdn['qkv']; z=gdn['z']; M0,M1=8192,4096
for w,fnc in [('w8',lambda sk,p0,p1: ext.dense_multi2(qkv['packed'],qkv['su'],x2048,qkv['sv'],sg[8192],torch.empty(M0,device=dev),p0,M0,z['packed'],z['su'],z['sv'],sg[4096],torch.empty(M1,device=dev),p1,M1,2048,sk,e.lut10,e.tb_mode)),
              ('w16',lambda sk,p0,p1: ext.dense_multi2_w16(qkv['packed'],qkv['su'],x2048,qkv['sv'],sg[8192],torch.empty(M0,device=dev),p0,M0,z['packed'],z['su'],z['sv'],sg[4096],torch.empty(M1,device=dev),p1,M1,2048,sk,e.lut10,e.tb_mode))]:
 for sk in ((16,) if w=='w8' else (16,32)):
  p0=torch.empty(M0*sk,device=dev); p1=torch.empty(M1*sk,device=dev)
  y0=torch.empty(M0,device=dev); y1=torch.empty(M1,device=dev)
  def fn(fnc=fnc,sk=sk,p0=p0,p1=p1):
   fnc(sk,p0,p1); ext.dense_epi2(p0,qkv['su'],sg[8192],y0,M0,sk,p1,z['su'],sg[4096],y1,M1,sk)
  print('qkv/z',w,'sk',sk,round(bench(fn),2),'us')
for w,fnc in [('w8',lambda sk,p: ext.dense_kernel(qsa['o_proj']['packed'],qsa['o_proj']['su'],x4096,qsa['o_proj']['sv'],sg[2048],torch.empty(2048,device=dev),p,2048,4096,sk,e.lut10,e.tb_mode)),
              ('w16',lambda sk,p: ext.dense_kernel_w16(qsa['o_proj']['packed'],qsa['o_proj']['su'],x4096,qsa['o_proj']['sv'],sg[2048],torch.empty(2048,device=dev),p,2048,4096,sk,e.lut10,e.tb_mode))]:
 for sk in ((8,16) if w=='w8' else (8,16,32)):
  p=torch.empty(2048*sk,device=dev); y=torch.empty(2048,device=dev); hh=torch.randn(8192,device=dev); inj=torch.randn(4,device=dev)
  def fn(fnc=fnc,sk=sk,p=p):
   fnc(sk,p); ext.dense_epi_addinj(p,qsa['o_proj']['su'],sg[2048],hh,inj,2048,sk)
  print('o_proj',w,'sk',sk,round(bench(fn),2),'us')
# multi3
q=qsa['q_proj']; k=qsa['k_proj']; v=qsa['v_proj']
for w,fnc in [('w8',lambda sk,p0,p1,p2: ext.dense_multi3(q['packed'],q['su'],x2048,q['sv'],sg[8192],torch.empty(8192,device=dev),p0,8192,k['packed'],k['su'],k['sv'],sg[512],torch.empty(512,device=dev),p1,512,v['packed'],v['su'],v['sv'],sg[512],torch.empty(512,device=dev),p2,512,2048,sk,e.lut10,e.tb_mode)),
              ('w16',lambda sk,p0,p1,p2: ext.dense_multi3_w16(q['packed'],q['su'],x2048,q['sv'],sg[8192],torch.empty(8192,device=dev),p0,8192,k['packed'],k['su'],k['sv'],sg[512],torch.empty(512,device=dev),p1,512,v['packed'],v['su'],v['sv'],sg[512],torch.empty(512,device=dev),p2,512,2048,sk,e.lut10,e.tb_mode))]:
 for sk in ((8,16) if w=='w8' else (8,16,32)):
  p0=torch.empty(8192*sk,device=dev); p1=torch.empty(512*sk,device=dev); p2=torch.empty(512*sk,device=dev); y0=torch.empty(8192,device=dev); y1=torch.empty(512,device=dev); y2=torch.empty(512,device=dev)
  def fn(fnc=fnc,sk=sk,p0=p0,p1=p1,p2=p2):
   fnc(sk,p0,p1,p2); ext.dense_epi3(p0,q['su'],sg[8192],y0,8192,sk,p1,k['su'],sg[512],y1,512,sk,p2,v['su'],sg[512],y2,512,sk)
  print('multi3',w,'sk',sk,round(bench(fn),2),'us')
# shared_down M2048,N512
sd=gdn['shared_down']
for w,fnc in [('w8',lambda sk,p: ext.dense_kernel(sd['packed'],sd['su'],x512,sd['sv'],sg[2048],torch.empty(2048,device=dev),p,2048,512,sk,e.lut10,e.tb_mode)),
              ('w16',lambda sk,p: ext.dense_kernel_w16(sd['packed'],sd['su'],x512,sd['sv'],sg[2048],torch.empty(2048,device=dev),p,2048,512,sk,e.lut10,e.tb_mode))]:
 for sk in (4,8,16):
  p=torch.empty(2048*sk,device=dev); yp=torch.randn(8*2048,device=dev); gl=torch.randn(1,device=dev); hh=torch.randn(8192,device=dev); inj=torch.randn(4,device=dev)
  def fn(fnc=fnc,sk=sk,p=p):
   fnc(sk,p); ext.moe_shared_epi_combine(p,sd['su'],sg[2048],yp,gl,hh,inj,2048,sk)
  print('shared_down',w,'sk',sk,round(bench(fn),2),'us')
