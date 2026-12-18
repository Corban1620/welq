import sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
e=Qwen4Engine(ROOT/'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125',verbose=False); ext=e.ext; dev=e.device; sg=e.signs; lay=e.layers[0]
sk=16; pq=torch.randn(8192*sk,device=dev); pz=torch.randn(4096*sk,device=dev)
yq0=torch.empty(8192,device=dev); yz0=torch.empty(4096,device=dev); conv0=torch.empty(8192,device=dev)
st0=torch.zeros_like(lay['conv_state']); ba0=torch.empty(64,device=dev)
ext.dense_epi2(pq,lay['qkv']['su'],sg[8192],yq0,8192,sk,pz,lay['z']['su'],sg[4096],yz0,4096,sk)
ext.gdn_conv_ba(yq0,lay['conv_w'],st0,conv0,e.mixed,lay['ba_w'],ba0,8192)
yq1=torch.empty(8192,device=dev); yz1=torch.empty(4096,device=dev); conv1=torch.empty(8192,device=dev)
st1=torch.zeros_like(lay['conv_state']); ba1=torch.empty(64,device=dev)
ext.gdn_epi2_convba(pq,lay['qkv']['su'],sg[8192],yq1,sk,pz,lay['z']['su'],sg[4096],yz1,sk,
                    lay['conv_w'],st1,conv1,e.mixed,lay['ba_w'],ba1)
torch.cuda.synchronize()
for nm,a,b in [('yqkv',yq0,yq1),('yz',yz0,yz1),('conv',conv0,conv1),('state',st0,st1),('ba',ba0,ba1)]:
 d=(a-b).abs(); print(nm,'max',float(d.max()),'rel',float(d.norm()/(b.norm()+1e-30)), 'a0',float(a.abs().max()))
# barrier probe
bc=torch.zeros(1,dtype=torch.int32,device=dev); bg=torch.zeros(1,dtype=torch.int32,device=dev)
st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
for nb,th in [(32,1024),(64,512),(96,256),(128,256),(160,256)]:
 for reps in (1,4,16):
  bc.zero_(); bg.zero_(); torch.cuda.synchronize()
  st.record(); ext.barrier_probe(bc,bg,nb,reps,th); en.record(); torch.cuda.synchronize()
  print('barrier',nb,th,'reps',reps,'us',round(st.elapsed_time(en)*1000,2))
