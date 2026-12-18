import sys,os,json,time,gc
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt117/scripts'),str(ROOT/'exp_opt/exp_opt118/scripts'),str(ROOT/'exp_opt/exp_opt119/scripts')]
import numpy as np,torch
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer,Qwen4MoeTextGatedResidual,Qwen4MoeTextRotaryEmbedding,create_compression_mask,create_recurrent_attention_mask
from packed118 import BASE
from forensic119_lib import decode_layer_state_lowmem,make_layer_from_sd
from welq.engine.qwen4_engine import Qwen4Engine,EngineNgEmbedding
V=ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'; DEV='cuda:0'; prompt=[100,200,300,400]
eng=Qwen4Engine(V,device=DEV,verbose=False)
caps={}; curs={'p':0}; hooks=[]
for L,lay in enumerate(eng.layers):
 def mk(L):
  def hk(mod,inp,out):
   if L<5: caps[(L,curs['p'])]=out[0,-1].detach().float().cpu().clone()
  return hk
 hooks.append(lay.register_forward_hook(mk(L)))
cache=eng.make_cache(64)
with torch.no_grad():
 for p,t in enumerate(prompt):
  curs['p']=p; eng.step(int(t),p,cache,compute_logits=False)
for h in hooks:h.remove()
del eng; gc.collect(); torch.cuda.empty_cache()
cfg=AutoConfig.from_pretrained(str(BASE),trust_remote_code=True); config=cfg.text_config if hasattr(cfg,'text_config') and cfg.text_config is not None else cfg; config._attn_implementation='eager'
wm=json.load(open(BASE/'model.safetensors.index.json'))['weight_map']
with torch.device('meta'): rot=Qwen4MoeTextRotaryEmbedding(config=config)
rot.to_empty(device=DEV); inv,scale=Qwen4MoeTextRotaryEmbedding.compute_default_rope_parameters(config); rot.inv_freq=inv.to(DEV,dtype=torch.bfloat16); rot.original_inv_freq=inv.clone().to(DEV,dtype=torch.bfloat16); rot.attention_scaling=scale
arr=np.memmap(str(V/'embed_tokens.bin'),dtype=np.uint16,mode='r',shape=(248320,2048))
emb=torch.from_numpy(np.asarray(arr[np.array([prompt])],dtype=np.uint16).copy()).view(torch.bfloat16).to(DEV); hidden=emb.repeat(1,1,4).contiguous()
am=torch.ones((1,4),dtype=torch.long,device=DEV); dummy=torch.empty((1,4,2048),dtype=torch.bfloat16,device=DEV)
conv=create_recurrent_attention_mask(config=config,inputs_embeds=dummy,attention_mask=am,cache=None); comp=create_compression_mask(config=config,inputs_embeds=dummy,attention_mask=am,cache=None)
pos=torch.arange(4,device=DEV).view(1,1,-1).expand(4,1,-1)[1:]; pe=rot(emb,pos); ng=EngineNgEmbedding(V,device=DEV)
for L in range(5):
 ld=torch.load(str(V/f'layer_{L:02d}.pt'),map_location='cpu',weights_only=False); sd=decode_layer_state_lowmem(ld,device=DEV,exp_bs=8); layer,_=make_layer_from_sd(config,L,sd,None,wm,device=DEV)
 if layer.ple is not None: layer.ple.ple_embedding.ngram_embedding=ng
 with torch.no_grad(): hidden=layer(hidden,position_embeddings=pe,attention_mask=comp,conv_mask=conv,cache=None,ple_input_ids=torch.tensor([prompt],device=DEV))
 print('=== L',L)
 for p in range(4):
  a=caps[(L,p)]; b=hidden[0,p].detach().float().cpu(); cos=float((a@b)/(a.norm()*b.norm())); rel=float((a-b).norm()/b.norm()); print(' p',p,'cos',round(cos,7),'rel',round(rel,5),'max',round(float((a-b).abs().max()),4))
 del layer,sd,ld; gc.collect(); torch.cuda.empty_cache()
