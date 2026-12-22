import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
import os,sys,time,torch
sys.path[:0]=['/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3','/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt142/scripts']
import common142 as C
from torch.utils.cpp_extension import load
torch.set_grad_enabled(False); dev=torch.device('cuda:0')
t0=time.time()
mod=load(name='muse_wmma_ext',sources=['welq/kernels/muse_wmma.hip'],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory='exp_opt/exp_opt142/work/wmma_build',verbose=False)
print('compiled',time.time()-t0,flush=True)
from welq.engine.muse_engine import MuseEngine
eng=MuseEngine(str(C.CKPT),max_ctx=4096,kv_dtype='bf16',verbose=False,build_dir=str(C.MUSE_BUILD),gemv_build_root=str(C.GEMV_BUILD),embed_host=True)
def ev(fn,n=30,warm=3):
 for _ in range(warm): fn()
 torch.cuda.synchronize(); e0=torch.cuda.Event(True); e1=torch.cuda.Event(True); e0.record()
 for _ in range(n): fn()
 e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1)/n
torch.manual_seed(0)
for kv_mode,dt in [(0,torch.uint16),(3,torch.float32)]:
 for local in (0,1):
  for pos in (127,511,2047,2048):
   if pos>=4000: continue
   maxctx=4096
   qraw=torch.randn(4096,device=dev); gate=torch.randn(4096,device=dev)
   kc=torch.randn(32,2,128,device=dev); vc=torch.randn(32,2,128,device=dev) # placeholder
   if local:
    kc=torch.randn(2048,2,128,device=dev); vc=torch.randn(2048,2,128,device=dev)
   else:
    kc=torch.randn(maxctx,2,128,device=dev); vc=torch.randn(maxctx,2,128,device=dev)
   if kv_mode==0:
    kc=kc.to(torch.bfloat16).view(torch.uint16).contiguous(); vc=vc.to(torch.bfloat16).view(torch.uint16).contiguous()
   else:
    kc=kc.contiguous(); vc=vc.contiguous()
   kscale=torch.zeros(2,dtype=torch.uint16,device=dev); vscale=torch.zeros(2,dtype=torch.uint16,device=dev)
   if local:
    ks=torch.zeros(2,dtype=torch.uint16,device=dev); vs=torch.zeros(2,dtype=torch.uint16,device=dev)
   else:
    ks=torch.zeros(2,dtype=torch.uint16,device=dev); vs=torch.zeros(2,dtype=torch.uint16,device=dev)
   pos_t=torch.tensor([pos],dtype=torch.int32,device=dev)
   out_old=torch.empty(4096,device=dev); out_new=torch.empty(4096,device=dev)
   pacc=eng.attn_pacc; pml=eng.attn_pml
   eps=eng.cfg.rms_norm_eps; qks=eng.cfg.qk_scale_factor
   eng.ext.muse_attn_split(qraw,gate,kc,vc,ks,vs,eng.inv_freq,out_old,pacc,pml,pos_t,local,kv_mode,eps,qks)
   t_old=ev(lambda: eng.ext.muse_attn_split(qraw,gate,kc,vc,ks,vs,eng.inv_freq,out_old,pacc,pml,pos_t,local,kv_mode,eps,qks))
   mod.muse_attn_wmma(qraw,gate,kc,vc,eng.inv_freq,out_new,pacc,pml,pos_t,local,kv_mode,eps,qks,maxctx)
   t_new=ev(lambda: mod.muse_attn_wmma(qraw,gate,kc,vc,eng.inv_freq,out_new,pacc,pml,pos_t,local,kv_mode,eps,qks,maxctx))
   d=(out_old-out_new).abs(); cos=torch.nn.functional.cosine_similarity(out_old[None],out_new[None]).item()
   print(f'kv{kv_mode} local{local} pos{pos}: old {t_old*1000:.1f}us new {t_new*1000:.1f}us maxdiff {d.max().item():.2e} rel {d.norm().item()/out_old.norm().item():.2e} cos {cos:.8f}',flush=True)
