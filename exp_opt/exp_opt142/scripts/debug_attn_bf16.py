import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
import os,sys,torch
sys.path[:0]=['/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3','/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt142/scripts']
import common142 as C
os.environ['WELQ_MUSE_WMMA_BUILD_DIR']=str(C.WORK/'wmma_build')
torch.set_grad_enabled(False); dev=torch.device('cuda:0')
from welq.engine.muse_engine import MuseEngine
ref=torch.load(str(C.WORK/'ref142.pt'),weights_only=False)
eng=MuseEngine(str(C.CKPT),max_ctx=4096,kv_dtype='bf16',verbose=False,build_dir=str(C.MUSE_BUILD),gemv_build_root=str(C.GEMV_BUILD),embed_host=True,capture_taps=True)
ids=ref['k0_p0_ids']
def run(use):
 eng.use_wmma_attn=use; eng.reset_state()
 for lay in eng.layers: lay['kc'].zero_();lay['vc'].zero_()
 for t in ids: eng.pre_step(t); eng.forward()
 torch.cuda.synchronize(); out=[];logs=[]
 for j in range(32):
  logs.append(eng.logits.detach().float().cpu().clone()); cur=int(eng.get_argmax()); out.append(cur)
  eng.pre_step(cur); eng.forward(); torch.cuda.synchronize()
 return logs,out
lo,oo=run(False); ln,on=run(True)
cos=[torch.nn.functional.cosine_similarity(a[None],b[None]).item() for a,b in zip(lo,ln)]
print('bf16 old vs new match',sum(int(a)==int(b) for a,b in zip(oo,on)),'/32 mincos',min(cos),'step0',cos[0],'first',oo[:8],on[:8])
