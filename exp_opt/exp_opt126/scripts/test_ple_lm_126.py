import sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
e=Qwen4Engine(ROOT/'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125',verbose=False); ext=e.ext; dev=e.device; lay=e.layers[1]
# PLE fused vs old
key=torch.randn(8192,device=dev); qry=torch.randn(8192,device=dev); val=torch.randn(2048,device=dev)
h0=torch.randn(8192,device=dev); h1=h0.clone(); st0=torch.zeros(9,8192,device=dev); st1=torch.zeros_like(st0)
kn0=torch.empty(8192,device=dev); qn0=torch.empty(8192,device=dev); g0=torch.empty(8192,device=dev); gn0=torch.empty(8192,device=dev)
# old path
from torch import nn
tmp=torch.empty_like(key); torch.empty_like(qry)
ext.rmsnorm(key,lay['ple_norm_key'],kn0,2048,4,0,1e-6)
ext.rmsnorm(h0,lay['ple_norm_query'],qn0,2048,4,0,1e-6)
ext.ple_gate(kn0,qn0,val,g0)
ext.rmsnorm(g0,lay['ple_norm_conv'],gn0,2048,4,0,1e-6)
ext.ple_short_conv(g0,gn0,lay['ple_conv'],st0,h0,8192)
# new path
ext.rmsnorm_dual(key,lay['ple_norm_key'],kn0,qry,lay['ple_norm_query'],qn0,2048,4,1e-6) # wrong qry not h; redo properly
kn1=torch.empty(8192,device=dev); qn1=torch.empty(8192,device=dev)
ext.rmsnorm_dual(key,lay['ple_norm_key'],kn1,h1,lay['ple_norm_query'],qn1,2048,4,1e-6)
ext.ple_gate_norm_conv(kn1,qn1,val,lay['ple_norm_conv'],lay['ple_conv'],st1,h1,8192,1e-6)
torch.cuda.synchronize()
for nm,a,b in [('keyn',kn0,kn1),('qn',qn0,qn1),('h',h0,h1),('state',st0,st1)]:
 d=(a-b).abs(); print(nm,'max',float(d.max()),'rel',float(d.norm()/(b.norm()+1e-30)))
# lmhead/argmax
payload=e.lm_payload; scales=e.lm_scales
xrot=torch.randn(2048,device=dev); lg1=torch.empty(e.V,device=dev); pv=torch.empty(8192,device=dev); pi=torch.empty(8192,dtype=torch.int32,device=dev); out=torch.empty(1,dtype=torch.int32,device=dev)
ext.lmhead_int6_fast(payload,scales,xrot,lg1,e.V,1024,pv,pi)
ext.argmax_warps_fin(pv,pi,8192,out)
# old lmhead via original? engine lmhead changed; compare argmax directly torch
torch.cuda.synchronize()
print('am',int(out.item()),'torch',int(lg1.argmax().item()),'logits max',float(lg1.abs().max()))
