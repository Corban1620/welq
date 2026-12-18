import sys,os,json,time,gc
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt117/scripts'),str(ROOT/'exp_opt/exp_opt118/scripts'),str(ROOT/'exp_opt/exp_opt119/scripts')]
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding,create_compression_mask,create_recurrent_attention_mask
from packed118 import BASE, decode_welq_packed_float
from forensic119_lib import decode_layer_state_lowmem,make_layer_from_sd
from welq.engine.qwen4_engine import Qwen4Engine,EngineNgEmbedding
V=ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'; DEV='cuda:0'; prompt=[100,200,300,400]
cfg=AutoConfig.from_pretrained(str(BASE),trust_remote_code=True); config=cfg.text_config if hasattr(cfg,'text_config') and cfg.text_config is not None else cfg; config._attn_implementation='eager'
wm=json.load(open(BASE/'model.safetensors.index.json'))['weight_map']
with torch.device('meta'): rot=Qwen4MoeTextRotaryEmbedding(config=config)
rot.to_empty(device=DEV); inv,scale=Qwen4MoeTextRotaryEmbedding.compute_default_rope_parameters(config)
rot.inv_freq=inv.to(DEV,dtype=torch.bfloat16); rot.original_inv_freq=inv.clone().to(DEV,dtype=torch.bfloat16); rot.attention_scaling=scale
arr=np.memmap(str(V/'embed_tokens.bin'),dtype=np.uint16,mode='r',shape=(248320,2048))
emb=torch.from_numpy(np.asarray(arr[np.array([prompt])],dtype=np.uint16).copy()).view(torch.bfloat16).to(DEV)
hidden0=emb.repeat(1,1,4).contiguous(); am=torch.ones((1,4),dtype=torch.long,device=DEV); dummy=torch.empty((1,4,2048),dtype=torch.bfloat16,device=DEV)
conv=create_recurrent_attention_mask(config=config,inputs_embeds=dummy,attention_mask=am,cache=None); comp=create_compression_mask(config=config,inputs_embeds=dummy,attention_mask=am,cache=None)
pos_ids=torch.arange(4,device=DEV).view(1,1,-1).expand(4,1,-1)[1:]; pe=rot(emb,pos_ids); ng=EngineNgEmbedding(V,device=DEV)
ld=torch.load(str(V/'layer_00.pt'),map_location='cpu',weights_only=False)
sd=decode_layer_state_lowmem(ld,device=DEV,exp_bs=8)
layer,_=make_layer_from_sd(config,0,sd,None,wm,device=DEV)
caps={}
def hk_mlp(m,i,o): caps['mlp_ref']=o.detach().float().cpu().clone()
layer.mlp.register_forward_hook(hk_mlp)
with torch.no_grad(): h_ref=layer(hidden0,position_embeddings=pe,attention_mask=comp,conv_mask=conv,cache=None,ple_input_ids=torch.tensor([prompt],device=DEV))
layer.mlp._forward_hooks.clear()
# decode float experts
t0=time.time()
Wgu_f=torch.empty((256,1024,2048),dtype=torch.float32,device=DEV)
Wdn_f=torch.empty((256,2048,512),dtype=torch.float32,device=DEV)
ex=ld['experts']
for d,out in [('gateup',Wgu_f),('down',Wdn_f)]:
 for rate,grp in ex[d].items():
  ids=list(grp['expert_ids']); E=len(ids); M,N=(1024,2048) if d=='gateup' else (2048,512)
  for a in range(0,E,8):
   b=min(E,a+8)
   Wd=decode_welq_packed_float(grp['packed'][a:b],grp['su'][a:b],grp['sv'][a:b],grp['Delta'][a:b],M,N,int(grp['k']),int(grp['L']),int(grp['n_lut']),device=DEV)
   for i in range(a,b): out[int(ids[i])].copy_(Wd[i-a])
   del Wd
print('decoded float experts',round(time.time()-t0,1),'s',flush=True)
class FloatExperts(torch.nn.Module):
 def __init__(self,Wgu,Wdn):
  super().__init__(); self.gu=Wgu; self.dn=Wdn; self.gate_up_proj=torch.empty(0); self.down_proj=torch.empty(0)
 def forward(self, hidden_states, top_k_index, top_k_weights):
  # hidden_states [N,2048] bf16; top_k_index [N,8] long; weights bf16
  N=hidden_states.shape[0]
  out=torch.zeros_like(hidden_states)
  for ei in torch.unique(top_k_index).tolist():
   if ei>=256: continue
   tidx,pos=torch.where(top_k_index==ei)
   cur=hidden_states[tidx].float()  # [nt,2048]
   gu=(cur @ self.gu[ei].T).to(torch.bfloat16).float()  # emulate bf16 output? engine rounds gateup output? kernel y_gu is float maybe not rounded? check later
   gate,up=gu[:,:512],gu[:,512:]
   act=(F.silu(gate)*up).to(torch.bfloat16).float()
   y=(act @ self.dn[ei].T).to(torch.bfloat16).float()
   y=y*top_k_weights[tidx,pos,None].float()
   out.index_add_(0,tidx,y.to(out.dtype))
  return out
FX=FloatExperts(Wgu_f,Wdn_f)
layer.mlp.experts=FX
print('before hyb fwd vram',torch.cuda.memory_allocated()/2**30,flush=True)
def hk_mlp2(m,i,o): caps['mlp_hyb']=o.detach().float().cpu().clone()
layer.mlp.register_forward_hook(hk_mlp2)
with torch.no_grad(): h_hyb=layer(hidden0,position_embeddings=pe,attention_mask=comp,conv_mask=conv,cache=None,ple_input_ids=torch.tensor([prompt],device=DEV))
def cmp(a,b,n):
 a=a.float().reshape(-1); b=b.float().reshape(-1); print(n,'rel',round(float((a-b).norm()/b.norm()),6),'cos',round(float((a@b)/(a.norm()*b.norm()+1e-30)),7),'maxd',round(float((a-b).abs().max()),5))
for p in range(4):
 cmp(caps['mlp_hyb'][0,p],caps['mlp_ref'][0,p],f'mlp p{p}')
 cmp(h_hyb[0,p],h_ref[0,p],f'layer p{p}')
