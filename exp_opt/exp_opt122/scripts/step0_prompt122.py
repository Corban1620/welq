"""exp122 Step0: layer-by-layer parity diagnostic current exp119 eager-wrapper Qwen4Engine
vs decoded v121 reference (qwen4_stream-equivalent HF layers) at pos0 token 100."""
from __future__ import annotations
import sys, os, json, time, math, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'exp_opt/exp_opt117/scripts'))
sys.path.insert(0, str(ROOT/'exp_opt/exp_opt118/scripts')); sys.path.insert(0, str(ROOT/'exp_opt/exp_opt119/scripts'))
sys.path.insert(0, str(ROOT/'exp_opt/exp_opt1/scripts')) if (ROOT/'exp_opt/exp_opt1/scripts').exists() else None
import numpy as np, torch
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer, Qwen4MoeTextGatedResidual, Qwen4MoeTextRotaryEmbedding,
    create_compression_mask, create_recurrent_attention_mask)
from packed118 import BASE, MIA_LAYER_GDN, MIA_LAYER_QSA, MIA_LAYER_L1
from forensic119_lib import decode_layer_state_lowmem, make_layer_from_sd
from qwen4_packed118 import decode_lm_head_int6, load_fixed_text
from welq.engine.qwen4_engine import Qwen4Engine, EngineNgEmbedding

V121 = ROOT / 'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'
DEV = 'cuda:0'

def cmp(a,b,name,log):
    a=a.float().reshape(-1).cpu(); b=b.float().reshape(-1).cpu()
    cos=float((a@b)/(a.norm()*b.norm()+1e-30)); rel=float((a-b).norm()/(b.norm()+1e-30)); mx=float((a-b).abs().max())
    log(name, cos=round(cos,8), rel=round(rel,6), maxdiff=round(mx,5), anorm=round(float(a.norm()),3), bnorm=round(float(b.norm()),3))
    return cos,rel,mx

def main():
    prompt=[100,200,300,400]; tk=prompt[-1]
    t0=time.time()
    logf=open(ROOT/'exp_opt/exp_opt122/work/step0_prompt122.log','w')
    def log(msg, **kw):
        line=f'[diag122] {msg} '+json.dumps(kw,sort_keys=True)
        print(line,flush=True); logf.write(line+'\n'); logf.flush()
    eng=Qwen4Engine(V121, device=DEV, verbose=True)
    log('engine loaded', wall=round(time.time()-t0,1), vram=round(torch.cuda.memory_allocated()/2**30,3))
    # capture engine layer outputs on single token pos0
    eng_caps=[]
    hooks=[]
    eng_curs={'pos':0}
    for L,lay in enumerate(eng.layers):
        def mk(L):
            def hook(mod, inp, out):
                if eng_curs['pos']==len(prompt)-1:
                    eng_caps.append((L, out[0,-1].detach().float().cpu().clone()))
            return hook
        hooks.append(lay.register_forward_hook(mk(L)))
    mixer_cap={}
    def mhook(mod, inp, out):
        if eng_curs['pos']==len(prompt)-1:
            mixer_cap['out']=out[0,-1].detach().float().cpu().clone()
    hooks.append(eng.mixer.register_forward_hook(mhook))
    cache=eng.make_cache(64)
    with torch.no_grad():
        for p,t in enumerate(prompt):
            eng_curs['pos']=p
            x, logits_e = eng.step(int(t), p, cache, compute_logits=True)
    for h in hooks: h.remove()
    log('engine step done', caps=len(eng_caps), mkeys=list(mixer_cap.keys()), vram=round(torch.cuda.memory_allocated()/2**30,3))
    eng_layer = {L:t for L,t in eng_caps if L not in [x[0] for x in []]}
    eng_mix = mixer_cap['out'][0,-1] if mixer_cap['out'].dim()==3 else mixer_cap['out']
    eng_logits = logits_e.detach().float().reshape(-1).cpu().clone()
    # reference: decoded v121 layers, one token prefill cache=None
    cfg=AutoConfig.from_pretrained(str(BASE), trust_remote_code=True)
    config=cfg.text_config if hasattr(cfg,'text_config') and cfg.text_config is not None else cfg
    config._attn_implementation='eager'
    wm=json.load(open(BASE/'model.safetensors.index.json'))['weight_map']
    with torch.device('meta'):
        rot=Qwen4MoeTextRotaryEmbedding(config=config)
    rot.to_empty(device=DEV)
    inv,scale=Qwen4MoeTextRotaryEmbedding.compute_default_rope_parameters(config)
    rot.inv_freq=inv.to(DEV,dtype=torch.bfloat16); rot.original_inv_freq=inv.clone().to(DEV,dtype=torch.bfloat16); rot.attention_scaling=scale
    arr=np.memmap(str(V121/'embed_tokens.bin'),dtype=np.uint16,mode='r',shape=(248320,2048))
    emb=torch.from_numpy(np.asarray(arr[np.array([prompt])],dtype=np.uint16).copy()).view(torch.bfloat16).to(DEV)
    hidden=emb.repeat(1,1,4).contiguous()
    am=torch.ones((1,len(prompt)),dtype=torch.long,device=DEV)
    dummy=torch.empty((1,len(prompt),2048),dtype=torch.bfloat16,device=DEV)
    conv=create_recurrent_attention_mask(config=config, inputs_embeds=dummy, attention_mask=am, cache=None)
    comp=create_compression_mask(config=config, inputs_embeds=dummy, attention_mask=am, cache=None)
    pos_ids=torch.arange(len(prompt),device=DEV).view(1,1,-1).expand(4,1,-1)[1:]
    pe=rot(emb, pos_ids)
    ng=EngineNgEmbedding(V121, device=DEV)
    ref_layers=[]
    mism=[]
    for L in range(40):
        ld=torch.load(str(V121/f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
        sd=decode_layer_state_lowmem(ld, device=DEV, exp_bs=8)
        layer,_=make_layer_from_sd(config, L, sd, None, wm, device=DEV)
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding=ng
        with torch.no_grad():
            hidden=layer(hidden, position_embeddings=pe, attention_mask=comp, conv_mask=conv, cache=None, ple_input_ids=torch.tensor([prompt],device=DEV))
        ref_last=hidden[0,-1].detach().float().cpu().clone()
        ref_layers.append(ref_last)
        cos,rel,mx=cmp(eng_layer[L], ref_last, f'L{L}', log)
        if cos<0.9999 or rel>0.015:
            mism.append((L,cos,rel,mx))
        del layer,sd,ld; gc.collect(); torch.cuda.empty_cache()
        if L%8==7 or L==39: log('ref layer done', L=L, wall=round(time.time()-t0,1), vram=round(torch.cuda.memory_allocated()/2**30,3))
    fixed=load_fixed_text(V121, device=DEV)
    with torch.device('meta'):
        mixer=Qwen4MoeTextGatedResidual(config, use_combine=False)
    miss,unexp=mixer.load_state_dict({k:v for k,v in fixed.items()}, strict=False, assign=True)
    assert not unexp and not miss
    with torch.no_grad(): ref_mix=mixer(hidden)[0,-1].detach().float().cpu()
    cmp(eng_mix, ref_mix, 'mixer', log)
    lm_meta=json.load(open(V121/'lm_head_meta.json'))
    Wlm=decode_lm_head_int6(V121, meta=lm_meta, device=DEV, dtype=torch.bfloat16)
    with torch.no_grad():
        ref_logits=(ref_mix.reshape(1,2048).to(DEV,dtype=torch.bfloat16).float() @ Wlm.to(DEV,dtype=torch.bfloat16).float().T).float().cpu()
    cmp(eng_logits, ref_logits, 'logits', log)
    log('mismatches', mism=mism)
    # also report engine vs ref argmax and exp119-like cos
    log('argmax', engine=int(eng_logits.argmax()), reference=int(ref_logits.argmax()))
if __name__=='__main__': main()
