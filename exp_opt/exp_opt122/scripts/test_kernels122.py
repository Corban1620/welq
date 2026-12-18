import os,sys,json,time,math,gc
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt118/scripts'),str(ROOT/'exp_opt/exp_opt119/scripts')]
import numpy as np, torch
from torch.utils.cpp_extension import load as _cpp_load
DEV='cuda:0'
EXT=None
RECORDS=[]
def add_record(name, cos=1.0, rel=0.0, max_abs=0.0, passed=True, **extra):
 rec=dict(kind='kernel_unit_test122', name=name, cos=float(cos), rel=float(rel), max_abs=float(max_abs),
          passed=bool(passed), **extra)
 RECORDS.append(rec)
 return rec
def get_ext():
 global EXT
 if EXT is None:
  bd=Path(os.environ.get('WELQ_Q4_DECODE_BUILD','/home/corba/exp122_work/extbuild_qwen4_decode')); bd.mkdir(parents=True,exist_ok=True)
  EXT=_cpp_load(name='qwen4_decode',sources=[str(ROOT/'welq/kernels/qwen4_decode.hip')],
                extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(bd),verbose=False)
 return EXT
def cmp(a,b,name):
 a=a.float().reshape(-1); b=b.float().reshape(-1)
 cos=float((a@b)/(a.norm()*b.norm()+1e-30)); rel=float((a-b).norm()/(b.norm()+1e-30)); mx=float((a-b).abs().max())
 print(f'{name}: cos={cos:.8f} rel={rel:.3e} max={mx:.4g}')
 add_record(name, cos=cos, rel=rel, max_abs=mx, passed=bool(cos>=0.99999))
 return cos,rel,mx
def main():
 ext=get_ext()
 print('ext loaded',flush=True)
 # basic tests
 g=torch.Generator(device='cpu').manual_seed(1)
 x=torch.randn(2048,generator=g).to(DEV)
 # rmsnorm group test
 G=2048; xin=torch.randn(8192,generator=g).to(DEV); w=torch.randn(8192,generator=g).to(torch.bfloat16).to(DEV)
 out=torch.empty_like(xin)
 ext.rmsnorm(xin,w,out,G,4,0,1e-6)
 xr=xin.view(4,2048); ref=xr*xr.pow(2).mean(-1,keepdim=True).add(1e-6).rsqrt(); ref=ref.reshape(-1)*(1+w.float())
 cmp(out,ref,'rmsnorm')
 # prewht test
 din=torch.ones(2048,device=DEV); xo=torch.empty_like(x)
 ext.prewht(x,din,xo,2048,2048)
 H=torch.ones((1,1),device=DEV)
 while H.shape[0]<2048: H=torch.cat([torch.cat([H,H],0),torch.cat([H,-H],0)],1)
 H=H*(2048**-0.5)
 cmp(xo,x@H,'prewht')
 # raw bf16 gemv test
 for (M,N) in [(4,8192),(256,2048),(8192,256),(32,2048),(512,2048)]:
  W=torch.randn(M,N,generator=g).to(torch.bfloat16).to(DEV); xx=torch.randn(N,generator=g).to(DEV); yy=torch.empty(M,device=DEV)
  for block,epi in [(1,0),(0,0),(1,1),(1,2)]:
   ext.gemv_bf16(xx,W,yy,M,N,block,epi)
   ref=xx@W.float().T
   if epi==1: ref=ref*0.25; ref=ref/(1+torch.exp(-ref))
   if epi==2: ref=2/(1+torch.exp(-(ref*0.25)))
   cos,r,m=cmp(yy,ref,f'gemv {M}x{N} b{block} e{epi}')
   assert cos>0.999999 and r<1e-4
 # dense linear test on actual layer0 qkv packed
 from packed118 import decode_welq_packed_float
 ld=torch.load(str(ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121/layer_00.pt'),map_location='cpu',weights_only=False)
 e=ld['tensors']['linear_attn.in_proj_z.weight']; M,N=int(e['M']),int(e['N'])
 packed=e['packed'].contiguous().to(DEV); su=(e['su'].float().reshape(-1)*float(e['Delta'].float().reshape(-1)[0])).to(DEV); sv=e['sv'].float().reshape(-1).to(DEV)
 din=torch.tensor([1.0 if ((i*2654435761)%2)==0 else -1.0 for i in range(N)],device=DEV)
 # actual deterministic_signs
 from welq.quant.moe_quant import deterministic_signs
 din=deterministic_signs(N,device=DEV); dout=deterministic_signs(M,device=DEV)
 from welq.codebooks.col256 import make_emit
 emit,luthalf=make_emit(int(e['k']),int(e['L']),int(e['n_lut'])); lut=torch.from_numpy(np.ascontiguousarray(luthalf).astype(np.float32).copy()).to(DEV)
 xx=torch.randn(N,generator=g).to(DEV)
 # reference exact float W @ x
 Wf=decode_welq_packed_float(e['packed'],e['su'],e['sv'],e['Delta'],M,N,int(e['k']),int(e['L']),int(e['n_lut']),device=DEV)[0].float()
 ref=Wf@xx
 xrot=torch.empty(N,device=DEV); ext.prewht(xx,din,xrot,N,2048)
 y=torch.empty(M,device=DEV); partials=torch.empty(16*M,device=DEV)
 for sk in (1,4,8,16):
  t0=time.time(); ext.dense_linear(packed,su,xrot,sv,dout,y,partials,M,N,sk,lut); torch.cuda.synchronize()
  cos,r,m=cmp(y,ref,f'dense {M}x{N} sk{sk}')
  assert cos>0.999999 and r<1e-5
 print('dense OK')
if __name__=='__main__': main()
