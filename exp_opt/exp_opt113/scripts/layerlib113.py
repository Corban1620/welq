"""Shared standalone Qwen3 layer forward helpers for exp113 sequential replay (bf16 weights, HF module ops)."""
import sys, os, json, time, gc, torch
sys.path[:0]=['../exp_opt113/scripts','../exp_opt112/scripts','../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from pathlib import Path
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding
LAYER_WEIGHTS=['input_layernorm.weight','post_attention_layernorm.weight',
               'self_attn.q_proj.weight','self_attn.k_proj.weight','self_attn.v_proj.weight','self_attn.o_proj.weight',
               'self_attn.q_norm.weight','self_attn.k_norm.weight',
               'mlp.gate_proj.weight','mlp.up_proj.weight','mlp.down_proj.weight']
class ShardReader:
    def __init__(self, model_dir):
        self.dir=Path(model_dir)
        wm=json.load(open(self.dir/'model.safetensors.index.json'))['weight_map']; self.wm=wm
        self.fhs={sh:safe_open(str(self.dir/sh),framework='pt') for sh in sorted(set(wm.values()))}
    def get(self,name):
        return self.fhs[self.wm[name]].get_tensor(name)
    def close(self):
        self.fhs.clear()
class LayerRunner:
    """Single reusable Qwen3DecoderLayer + rotary embedding loaded from a HF model dir (bf16)."""
    def __init__(self, model_dir, device='cuda:0'):
        self.dir=Path(model_dir); self.dev=torch.device(device)
        self.cfg=AutoConfig.from_pretrained(str(self.dir)); self.cfg._attn_implementation='sdpa'
        self.shards=ShardReader(self.dir)
        self.layer=Qwen3DecoderLayer(self.cfg,0).to(self.dev,dtype=torch.bfloat16).eval()
        self.rot=Qwen3RotaryEmbedding(self.cfg).to(self.dev).eval()
        self._pe={}
    def load_teacher(self,L):
        pref=f'model.layers.{L}.'
        sd={n:self.shards.get(pref+n).to(self.dev,dtype=torch.bfloat16) for n in LAYER_WEIGHTS}
        self.layer.load_state_dict(sd,strict=True)
        return sd
    def set_weight(self,sub,name,W):
        # sub e.g. 'self_attn' or 'mlp'; name e.g. 'q_proj'
        mod=self.layer
        for part in sub.split('.'):
            mod=getattr(mod,part)
        getattr(mod,name).weight.data.copy_(W.to(self.dev,dtype=torch.bfloat16))
    def pe(self,T=1024):
        if T not in self._pe:
            pos=torch.arange(T,device=self.dev).unsqueeze(0)
            dummy=torch.zeros(1,T,1,device=self.dev,dtype=torch.bfloat16)
            self._pe[T]=self.rot(dummy,pos)
        return self._pe[T]
    def close(self):
        self.shards.close()

def embed_tokens_cpu(model_dir, wins, device='cuda:0'):
    """Return CPU bf16 tensor [nwin,1024,4096] of embeddings for list of [1024] token tensors."""
    from safetensors import safe_open
    p=Path(model_dir); wm=json.load(open(p/'model.safetensors.index.json'))['weight_map']
    with safe_open(str(p/wm['model.embed_tokens.weight']),framework='pt') as f:
        E=f.get_tensor('model.embed_tokens.weight')
    out=torch.empty((len(wins),1024,E.shape[1]),dtype=torch.bfloat16)
    for i,w in enumerate(wins):
        out[i]=E[w.long()]
    return out
