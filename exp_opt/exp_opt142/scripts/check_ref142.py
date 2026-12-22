from __future__ import annotations
import os,sys,time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt142/scripts')]
import torch
import common142 as C
os.environ['WELQ_MUSE_WMMA_BUILD_DIR']=str(C.WORK/'wmma_build')
@torch.no_grad()
def main():
 torch.set_grad_enabled(False); dev=torch.device('cuda:0')
 ref=torch.load(str(C.WORK/'ref142.pt'),weights_only=False)
 from welq.engine.muse_engine import MuseEngine
 eng=MuseEngine(str(C.CKPT),max_ctx=4096,kv_dtype='fp32',verbose=False,build_dir=str(C.MUSE_BUILD),gemv_build_root=str(C.GEMV_BUILD),embed_host=True,capture_taps=True)
 eng.reset_state(); eng.capture_graph(); eng.reset_state()
 allok=True
 for pi in (0,1):
  ids=ref[f'k0_p{pi}_ids']; gen=ref[f'k0_p{pi}_gen']; rl=ref[f'k0_p{pi}_logits']; rt=ref[f'k0_p{pi}_taps']
  eng.reset_state()
  for t in ids: eng.pre_step(t); eng.graph.replay()
  torch.cuda.synchronize()
  cur=int(eng.get_argmax()); mins=[]; out=[]
  for j in range(32):
   lg=eng.logits.detach().float().cpu()
   cos=torch.nn.functional.cosine_similarity(lg[None],rl[j][None]).item(); mins.append(cos)
   out.append(int(cur))
   eng.pre_step(int(cur)); eng.graph.replay(); torch.cuda.synchronize(); cur=int(eng.get_argmax())
  match=sum(int(a==int(b)) for a,b in zip(out,gen))
  print('K0 p',pi,'match',match,'/32 mincos',min(mins),'maxdiff', (eng.logits.detach().float().cpu()-rl[-1]).abs().max().item(),flush=True)
  allok = allok and match==32 and min(mins)>=0.99999
 print('K0_REF_PASS' if allok else 'K0_REF_FAIL')
if __name__=='__main__': main()
