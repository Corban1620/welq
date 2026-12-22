from __future__ import annotations
import os,sys,json,time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt142/scripts')]
import torch, numpy as np
import common142 as C
os.environ['WELQ_MUSE_WMMA_BUILD_DIR']=str(C.WORK/'wmma_build')
@torch.no_grad()
def main():
 torch.set_grad_enabled(False); dev=torch.device('cuda:0')
 tok=C.load_tok(); suite=[json.loads(l) for l in open(C.EVAL/'eval_muse_11domain.jsonl') if l.strip()]
 prompts=[]
 for r in suite[:2]:
  msgs=[m for m in r['messages'] if m['role'] in ('system','user')][:2]
  txt=C.render_muse(tok,msgs)
  ids=[int(x) for x in tok(txt,add_special_tokens=False)['input_ids']][-128:]
  prompts.append(ids)
 from welq.engine.muse_engine import MuseEngine
 from welq.engine.muse_dflash2 import MuseDFlash2
 ref={}
 eng=MuseEngine(str(C.CKPT),max_ctx=4096,kv_dtype='fp32',verbose=False,build_dir=str(C.MUSE_BUILD),gemv_build_root=str(C.GEMV_BUILD),embed_host=True,capture_taps=True)
 eng.reset_state(); eng.capture_graph(); eng.reset_state()
 for pi,ids in enumerate(prompts):
  eng.reset_state()
  # prefill prompt via graph (identical sequential path)
  lg_list=[]; taps_list=[]
  for t in ids:
   eng.pre_step(t); eng.graph.replay()
  torch.cuda.synchronize()
  gen=[]
  cur=int(eng.get_argmax())
  for j in range(32):
   lg_list.append(eng.logits.detach().float().cpu().clone())
   taps_list.append(eng.tap_dev.detach().float().cpu().clone())
   gen.append(int(cur))
   eng.pre_step(int(cur)); eng.graph.replay(); torch.cuda.synchronize()
   cur=int(eng.get_argmax())
  ref[f'k0_p{pi}_ids']=ids; ref[f'k0_p{pi}_gen']=torch.tensor(gen,dtype=torch.int32)
  ref[f'k0_p{pi}_logits']=torch.stack(lg_list); ref[f'k0_p{pi}_taps']=torch.stack(taps_list)
  print('captured K0 prompt',pi,len(ids),'gen first',gen[:8],flush=True)
 # MR8 logits batch on prompt0 tokens
 eng.ensure_mr(); eng.capture_mr_graphs((8,))
 eng.reset_state()
 for lay in eng.layers: lay['kc'].zero_(); lay['vc'].zero_()
 ids0=prompts[0]
 for tp in range(0,64,8):
  eng.batch_forward(ids0[tp:tp+8],tp)
  torch.cuda.synchronize()
  ref[f'mr8_lg_{tp}']=eng.mr_logits[:8].detach().float().cpu().clone()
  ref[f'mr8_tap_{tp}']=eng.mr_tap[:,:8].detach().float().cpu().clone()
 print('captured MR8',flush=True)
 # DFlash draft outputs with synthetic context
 df=MuseDFlash2(eng,assistant_path=str(C.ASSIST),build_dir=str(C.VBUILD),verbose=False)
 df.reset_context()
 taps=torch.randn(64,5,eng.H,dtype=torch.bfloat16,device=dev)*0.1
 positions=torch.arange(64,dtype=torch.long,device=dev)
 df.append_context_batch(taps,positions)
 outs=[]
 for ai,pos in [([200000],64),([1234],100),([200000],200)]:
  d,c=df.draft(ai[0],pos); outs.append((d,c))
 ref['draft_outs']=outs
 print('captured draft',outs[0][0][:5],outs[0][1][:5],flush=True)
 torch.save(ref,str(C.WORK/'ref142.pt'))
 print('saved',C.WORK/'ref142.pt',flush=True)
if __name__=='__main__': main()
