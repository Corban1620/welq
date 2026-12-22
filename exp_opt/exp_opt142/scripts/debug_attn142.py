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
ids=ref['k0_p0_ids']; rl=ref['k0_p0_logits']
def run(use):
 eng.use_wmma_attn=use; eng.reset_state()
 for lay in eng.layers: lay['kc'].zero_();lay['vc'].zero_();lay['ks'].zero_();lay['vs'].zero_()
 out=[]
 for t in ids[:4]:
  eng.pre_step(t); eng.forward(); torch.cuda.synchronize(); out.append(eng.logits.detach().float().cpu().clone())
 return out
o_old=run(False); o_new=run(True)
for i in range(4):
 print('step',i,'old-refcos',torch.nn.functional.cosine_similarity(o_old[i][None],rl[i][None]).item(),
       'new-refcos',torch.nn.functional.cosine_similarity(o_new[i][None],rl[i][None]).item(),
       'new-oldcos',torch.nn.functional.cosine_similarity(o_new[i][None],o_old[i][None]).item(),
       'maxdiff',(o_new[i]-o_old[i]).abs().max().item(),flush=True)
print('argmax old0 new0 ref0',int(o_old[0].argmax()),int(o_new[0].argmax()),int(rl[0].argmax()))
# now compare b_attn at first layer step0 old vs new: create fresh engines sequentially capture b_attn
