import sys,os,json,gc
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3'); sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt117/scripts'),str(ROOT/'exp_opt/exp_opt118/scripts'),str(ROOT/'exp_opt/exp_opt119/scripts')]
import numpy as np,torch
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer,create_compression_mask,create_recurrent_attention_mask,Qwen4MoeTextRotaryEmbedding
from packed118 import BASE
from forensic119_lib import decode_layer_state_lowmem,make_layer_from_sd
from welq.engine.qwen4_engine import Qwen4Engine,EngineNgEmbedding
V=ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'; DEV='cuda:0'; prompt=[100,200,300,400]
eng=Qwen4Engine(V,device=DEV,verbose=False); caps={'in':{},'out':{},'ng':{}}; curs={'p':0}
def pre(mod,inp):
 caps['in'][curs['p']]=inp[0][0,-1].detach().float().cpu().clone()
def post(mod,inp,out): caps['out'][curs['p']]=out[0,-1].detach().float().cpu().clone()
def ngpost(mod,inp,out):
 caps['ng'][curs['p']]=(inp[0].detach().cpu().clone(), out.detach().float().cpu().clone())
h1=eng.layers[1].register_forward_pre_hook(pre); h2=eng.layers[1].ple.register_forward_hook(post); h3=eng.layers[1].ple.ple_embedding.ngram_embedding.register_forward_hook(ngpost)
cache=eng.make_cache(64)
with torch.no_grad():
 for p,t in enumerate(prompt): curs['p']=p; eng.step(int(t),p,cache,compute_logits=False)
for h in (h1,h2,h3): h.remove()
# decode layer1 ref
cfg=AutoConfig.from_pretrained(str(BASE),trust_remote_code=True); config=cfg.text_config if hasattr(cfg,'text_config') and cfg.text_config is not None else cfg; config._attn_implementation='eager'
ld=torch.load(str(V/'layer_01.pt'),map_location='cpu',weights_only=False); sd=decode_layer_state_lowmem(ld,device=DEV,exp_bs=8)
wm=json.load(open(BASE/'model.safetensors.index.json'))['weight_map']; layer,_=make_layer_from_sd(config,1,sd,None,wm,device=DEV); layer.ple.ple_embedding.ngram_embedding=EngineNgEmbedding(V,device=DEV)
# ref PLE full prefill on same hidden inputs
hin=torch.stack([caps['in'][p] for p in range(4)],dim=0).unsqueeze(0).to(DEV)
am=torch.ones((1,4),dtype=torch.long,device=DEV); ids=torch.tensor([prompt],device=DEV)
with torch.no_grad(): pout=layer.ple(hin,ids,None,conv_mask=None)
for p in range(4):
 a=caps['out'][p]; b=pout[0,p].float().cpu(); cos=float((a@b)/(a.norm()*b.norm())); print('PLE p',p,'cos',round(cos,7),'rel',round(float((a-b).norm()/b.norm()),5),'anorm',round(float(a.norm()),3))
 print('  ng out p',p,'shape',caps['ng'][p][1].shape,'ngids',caps['ng'][p][0].tolist()[:1])
