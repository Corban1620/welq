import time, torch
from welq.engine.qwen4_engine import Qwen4Engine, V121
e=Qwen4Engine(V121,verbose=False); ext=e.ext; dev=e.device
st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
def bench(fn,n=100):
 for _ in range(5): fn()
 torch.cuda.synchronize(); st.record()
 for _ in range(n): fn()
 en.record(); torch.cuda.synchronize(); return st.elapsed_time(en)/n
x=torch.randn(8192,device=dev); w=torch.randn(8192,device=dev).to(torch.bfloat16); out=torch.empty_like(x)
print('rmsnorm us',bench(lambda: ext.rmsnorm(x,w,out,2048,4,0,1e-6))*1e3)
iw=torch.randn(4,8192,device=dev).to(torch.bfloat16); inj=torch.empty(4,device=dev)
print('hc_norm_inj us',bench(lambda: ext.hc_norm_inj(x,w,iw,out,inj,1e-6))*1e3)
print('hc_norm only us',bench(lambda: ext.hc_norm_inj(x,w,e.empty_f32,out,e.empty_f32,1e-6))*1e3)
down=torch.randn(256,8192,device=dev).to(torch.bfloat16); y=torch.empty(256,device=dev)
print('hc_down blockrow256 us',bench(lambda: ext.gemv_bf16(out,down,y,256,8192,1,1))*1e3)
print('hc_down blockrow1024 us',bench(lambda: ext.gemv_bf16(out,down,y,256,8192,2,1))*1e3)
up=torch.randn(8192,256,device=dev).to(torch.bfloat16); y2=torch.empty(8192,device=dev); x2=torch.randn(256,device=dev)
print('hc_up warprow us',bench(lambda: ext.gemv_bf16(x2,up,y2,8192,256,0,0))*1e3)
rout=torch.randn(256,device=dev); ids=torch.empty(8,dtype=torch.int32,device=dev); wts=torch.empty(8,device=dev)
print('router us',bench(lambda: ext.router_topk(rout,ids,wts))*1e3)
print('hc_mix_prewht us',bench(lambda: ext.hc_mix_prewht(out,y2,e.signs[2048],x2,y2))*1e3)
# single tiny kernel baseline
tok=torch.zeros(1,dtype=torch.int32,device=dev); h=torch.empty(8192,device=dev)
print('embed us',bench(lambda: ext.embed(e.embed,tok,h,2048))*1e3)
# dense one matrix bench
lay=e.layers[0]; dm=lay['qkv']; xr=torch.randn(2048,device=dev); y3=torch.empty(8192,device=dev)
for sk in (1,4,8,16):
 print('dense qkv sk',sk,'us',bench(lambda sk=sk: ext.dense_linear(dm['packed'],dm['su'],xr,dm['sv'],e.signs[8192],y3,e.partials,8192,2048,sk,e.lut10),50)*1e3)
