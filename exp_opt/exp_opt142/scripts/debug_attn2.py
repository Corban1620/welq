import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
import os,sys,torch
sys.path[:0]=['/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3','/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt142/scripts']
import common142 as C
os.environ['WELQ_MUSE_WMMA_BUILD_DIR']=str(C.WORK/'wmma_build')
torch.set_grad_enabled(False); dev=torch.device('cuda:0')
from welq.engine.muse_engine import MuseEngine
ref=torch.load(str(C.WORK/'ref142.pt'),weights_only=False)
eng=MuseEngine(str(C.CKPT),max_ctx=4096,kv_dtype='fp32',verbose=False,build_dir=str(C.MUSE_BUILD),gemv_build_root=str(C.GEMV_BUILD),embed_host=True,capture_taps=True)
ids=ref['k0_p0_ids']; rl=ref['k0_p0_logits']; gen=ref['k0_p0_gen']
def run(use,graph=False):
 eng.use_wmma_attn=use; eng.reset_state()
 for lay in eng.layers: lay['kc'].zero_();lay['vc'].zero_();lay['ks'].zero_();lay['vs'].zero_()
 if graph:
  eng.capture_graph(); eng.reset_state()
 for t in ids:
  eng.pre_step(t)
  if graph: eng.graph.replay()
  else: eng.forward()
 torch.cuda.synchronize()
 out=[]; logs=[]
 for j in range(32):
  lg=eng.logits.detach().float().cpu().clone(); logs.append(lg)
  cur=int(eng.get_argmax()); out.append(cur)
  eng.pre_step(cur)
  if graph: eng.graph.replay()
  else: eng.forward()
  torch.cuda.synchronize()
 return logs,out
for use,graph in [(False,False),(True,False),(False,True),(True,True)]:
 logs,out=run(use,graph)
 cos=[torch.nn.functional.cosine_similarity(l[None],r[None]).item() for l,r in zip(logs,rl)]
 match=sum(int(a)==int(b) for a,b in zip(out,gen))
 print('use',use,'graph',graph,'match',match,'/32 mincos',min(cos),'step0cos',cos[0],'first',out[:5],flush=True)
