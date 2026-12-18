import sys,os,json,time,gc
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt117/scripts'),str(ROOT/'exp_opt/exp_opt118/scripts'),str(ROOT/'exp_opt/exp_opt119/scripts')]
import numpy as np, torch
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding,create_compression_mask,create_recurrent_attention_mask
from packed118 import BASE
from forensic119_lib import decode_layer_state_lowmem,make_layer_from_sd
from welq.engine.qwen4_engine import Qwen4Engine,EngineNgEmbedding
V=ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'; DEV='cuda:0'; prompt=[100,200,300,400]
def cmp(a,b):
 a=a.float().reshape(-1).cpu(); b=b.float().reshape(-1).cpu(); return round(float((a-b).norm()/b.norm()),6), round(float((a@b)/(a.norm()*b.norm()+1e-30)),7), round(float((a-b).abs().max()),5)
t0=time.time(); eng=Qwen4Engine(V,device=DEV,verbose=False); print('eng loaded',round(time.time()-t0,1),flush=True)
caps={'eng':{},'ref':{}}
def mkhooks(tag, cur):
 rec=caps[tag]
 def add(name):
  def hk(mod,inp,out):
   if tag=='eng': k=cur['p']
   else: k=None
   def store(val):
    if isinstance(val,(tuple,list)): val=val[0]
    if not torch.is_tensor(val): return
    if tag=='eng': rec[(name,k)]=val.detach().float().cpu().clone()
    else: rec[name]=val.detach().float().cpu().clone()
   store(out)
  return hk
 return add
# hooks engine L0,L1
cur={'p':0}
for L in (0,1):
 lay=eng.layers[L]
 lay.register_forward_hook(lambda mod,inp,out,L=L: caps['eng'].__setitem__(('pre',L,cur['p']),inp[0].detach().float().cpu().clone()))
 lay.register_forward_hook(lambda mod,inp,out,L=L: caps['eng'].__setitem__(('post',L,cur['p']),out.detach().float().cpu().clone()))
 for nm in ['attn_hyper_connection','mlp_hyper_connection','linear_attn','self_attn','mlp']:
  if hasattr(lay,nm):
   getattr(lay,nm).register_forward_hook(lambda mod,inp,out,L=L,nm=nm: (lambda val: caps['eng'].__setitem__((nm,L,cur['p']), (val[0] if isinstance(val,(tuple,list)) else val).detach().float().cpu().clone()))(out))
 if lay.ple is not None:
  lay.ple.register_forward_hook(lambda mod,inp,out,L=L: caps['eng'].__setitem__(('ple',L,cur['p']),out.detach().float().cpu().clone()))
 # router outputs
 def mkrouter(tag,rec,L):
  def hk(mod,inp,out):
    lo,sc,idx=out
    kk=cur['p'] if tag=='eng' else None
    for nm,v in [('rlog',lo),('rsc',sc),('ridx',idx)]:
      key=(nm,L,kk) if tag=='eng' else (nm,L)
      rec[key]=v.detach().float().cpu().clone()
  return hk
 lay.mlp.gate.register_forward_hook(mkrouter('eng',caps['eng'],L))
cache=eng.make_cache(64)
with torch.no_grad():
 for p,t in enumerate(prompt):
  cur['p']=p; eng.step(int(t),p,cache,compute_logits=False)
del eng; gc.collect(); torch.cuda.empty_cache()
print('eng step done',flush=True)
# ref layers 0,1 full prefill
cfg=AutoConfig.from_pretrained(str(BASE),trust_remote_code=True); config=cfg.text_config if hasattr(cfg,'text_config') and cfg.text_config is not None else cfg; config._attn_implementation='eager'
print('norm_topk_prob', getattr(config,'norm_topk_prob',None),'topk',config.num_experts_per_tok,'n_exp',config.num_experts)
wm=json.load(open(BASE/'model.safetensors.index.json'))['weight_map']
with torch.device('meta'): rot=Qwen4MoeTextRotaryEmbedding(config=config)
rot.to_empty(device=DEV); inv,scale=Qwen4MoeTextRotaryEmbedding.compute_default_rope_parameters(config)
rot.inv_freq=inv.to(DEV,dtype=torch.bfloat16); rot.original_inv_freq=inv.clone().to(DEV,dtype=torch.bfloat16); rot.attention_scaling=scale
arr=np.memmap(str(V/'embed_tokens.bin'),dtype=np.uint16,mode='r',shape=(248320,2048))
emb=torch.from_numpy(np.asarray(arr[np.array([prompt])],dtype=np.uint16).copy()).view(torch.bfloat16).to(DEV)
hidden0=emb.repeat(1,1,4).contiguous(); am=torch.ones((1,4),dtype=torch.long,device=DEV); dummy=torch.empty((1,4,2048),dtype=torch.bfloat16,device=DEV)
conv=create_recurrent_attention_mask(config=config,inputs_embeds=dummy,attention_mask=am,cache=None); comp=create_compression_mask(config=config,inputs_embeds=dummy,attention_mask=am,cache=None)
pos_ids=torch.arange(4,device=DEV).view(1,1,-1).expand(4,1,-1)[1:]; pe=rot(emb,pos_ids); ng=EngineNgEmbedding(V,device=DEV)
hidden=hidden0
for L in (0,1):
 t1=time.time(); ld=torch.load(str(V/f'layer_{L:02d}.pt'),map_location='cpu',weights_only=False); sd=decode_layer_state_lowmem(ld,device=DEV,exp_bs=8); layer,_=make_layer_from_sd(config,L,sd,None,wm,device=DEV)
 if layer.ple is not None: layer.ple.ple_embedding.ngram_embedding=ng
 layer.register_forward_hook(lambda mod,inp,out,L=L: caps['ref'].__setitem__(('pre',L),inp[0].detach().float().cpu().clone()))
 layer.register_forward_hook(lambda mod,inp,out,L=L: caps['ref'].__setitem__(('post',L),out.detach().float().cpu().clone()))
 for nm in ['attn_hyper_connection','mlp_hyper_connection','linear_attn','self_attn','mlp']:
  if hasattr(layer,nm):
   getattr(layer,nm).register_forward_hook(lambda mod,inp,out,L=L,nm=nm: (lambda val: caps['ref'].__setitem__((nm,L), (val[0] if isinstance(val,(tuple,list)) else val).detach().float().cpu().clone()))(out))
 if layer.ple is not None:
  layer.ple.register_forward_hook(lambda mod,inp,out,L=L: caps['ref'].__setitem__(('ple',L),out.detach().float().cpu().clone()))
 layer.mlp.gate.register_forward_hook(mkrouter('ref',caps['ref'],L))
 with torch.no_grad(): hidden=layer(hidden,position_embeddings=pe,attention_mask=comp,conv_mask=conv,cache=None,ple_input_ids=torch.tensor([prompt],device=DEV))
 print('ref layer',L,'built+run',round(time.time()-t1,1),flush=True)
 del layer,sd,ld; gc.collect(); torch.cuda.empty_cache()
print('=== comparisons (p=0..3), rel,cos,max')
for L in (0,1):
 print('LAYER',L)
 for p in range(4):
  print(' p',p,'pre',cmp(caps['eng'][('pre',L,p)][:, -1] if caps['eng'][('pre',L,p)].dim()==3 else caps['eng'][('pre',L,p)][0,-1], caps['ref'][('pre',L)][0,p]))
  for nm in ['ple','attn_hyper_connection','linear_attn','self_attn','mlp_hyper_connection','mlp']:
   if (nm,L,p) in caps['eng']:
    a=caps['eng'][(nm,L,p)]; b=caps['ref'][(nm,L)]
    # engine capture shape [1,1,..] or [1,4?]; ref [1,4,...]
    a=a.reshape(-1) if a.numel()==b[0,p].numel() else a
    print('  ',nm,'p',p,cmp(a, b[0,p] if b.dim()>1 else b))
  print('   post p',p,cmp(caps['eng'][('post',L,p)][0,-1],caps['ref'][('post',L)][0,p]))
  if ('ridx',L,p) in caps['eng']:
   ei=caps['eng'][('ridx',L,p)].reshape(-1); ri=caps['ref'][('ridx',L)].reshape(-1,8)[p]
   print('   ridx eng',ei.tolist(),'ref',ri.tolist(),'match',bool((ei.to(torch.int64)==ri).all()))
   print('   rsc ',cmp(caps['eng'][('rsc',L,p)], caps['ref'][('rsc',L)][p]))
   print('   rlog',cmp(caps['eng'][('rlog',L,p)], caps['ref'][('rlog',L)][p]))
