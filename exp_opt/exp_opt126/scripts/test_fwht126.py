import sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
e=Qwen4Engine(ROOT/'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125',verbose=False); ext=e.ext; dev=e.device; sg=e.signs; lay=e.layers[0]
def fwht_torch(x,blk):
 y=x.clone(); step=1
 while step<blk:
  a=y.reshape(-1,blk); idx=torch.arange(blk,device=x.device); low=idx[(idx&step)==0]; high=low|step
  tmp=a[:,low].clone(); a[:,low]=tmp+a[:,high]; a[:,high]=tmp-a[:,high]; step*=2
 return y.reshape_as(x)
norm=torch.randn(8192,device=dev); up=torch.randn(8192,device=dev); din=torch.randn(2048,device=dev)
mixed=torch.empty(2048,device=dev); xrot=torch.empty(2048,device=dev)
ext.hc_mix_prewht(norm,up,din,mixed,xrot); torch.cuda.synchronize()
ref_mixed=(0.25*(torch.sigmoid(up[:2048])*norm[:2048]+torch.sigmoid(up[2048:4096])*norm[2048:4096]+torch.sigmoid(up[4096:6144])*norm[4096:6144]+torch.sigmoid(up[6144:])*norm[6144:]))
ref_x=fwht_torch(mixed*din,2048)*2048**-0.5
print('hc_mix mixed',float((mixed-ref_mixed).abs().max()),'xrot',float((xrot-ref_x).abs().max()))
x=torch.randn(4096,device=dev); d=torch.randn(4096,device=dev); out=torch.empty(4096,device=dev)
ext.prewht(x,d,out,4096,2048); torch.cuda.synchronize()
ref=fwht_torch((x*d).reshape(2,2048),2048).reshape(4096)*2048**-0.5
print('prewht max',float((out-ref).abs().max()))
attn=torch.randn(4096,device=dev); gate=torch.randn(4096,device=dev); out2=torch.empty(4096,device=dev)
ext.gate_prewht4096(attn,gate,d,out2); torch.cuda.synchronize()
ref2=fwht_torch((attn*torch.sigmoid(gate)*d).reshape(2,2048),2048).reshape(4096)*2048**-0.5
print('gate_prewht max',float((out2-ref2).abs().max()))
sk=16; M=512; pg=torch.randn(M*sk,device=dev); pu=torch.randn(M*sk,device=dev)
g=lay['shared_gate']; u=lay['shared_up']; yg=torch.empty(M,device=dev); yu=torch.empty(M,device=dev); xa0=torch.empty(M,device=dev); xa1=torch.empty(M,device=dev)
ext.dense_epi2(pg,g['su'],sg[512],yg,M,sk,pu,u['su'],sg[512],yu,M,sk)
ext.act_prewht512(yg,yu,sg[512],xa0)
ext.mlp_shared_epi_act(pg,g['su'],pu,u['su'],sg[512],sg[512],xa1,sk,sk)
torch.cuda.synchronize()
print('mlp max',float((xa0-xa1).abs().max()))
x2=torch.randn(256,device=dev); Wb=torch.randn(8192,256,device=dev).to(torch.bfloat16); y2=torch.empty(8192,device=dev)
ext.gemv_bf16(x2,Wb,y2,8192,256,0,0); torch.cuda.synchronize()
refy=(x2@Wb.float().T)
print('warprow2 max',float((y2-refy).abs().max()),'rel',float((y2-refy).norm()/refy.norm()))
