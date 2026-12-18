"""exp119 Part B parity audit: 32-token greedy engine vs v119 streaming packed reference."""
from __future__ import annotations
import sys, os, json, time, gc, torch, numpy as np
ROOT='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3'
sys.path.insert(0,ROOT); sys.path.insert(0,ROOT+'/exp_opt/exp_opt117/scripts'); sys.path.insert(0,ROOT+'/exp_opt/exp_opt118/scripts'); sys.path.insert(0,ROOT+'/exp_opt/exp_opt119/scripts')
from qwen4_stream117 import Qwen4StreamModel
from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask, create_recurrent_attention_mask, Qwen4MoeTextGatedResidual
from packed118 import BASE
from forensic119_lib import decode_layer_state_lowmem, make_layer_from_sd
from eval_packed119 import apply_sidecar_to_layer_data
from qwen4_packed118 import decode_lm_head_int6, load_fixed_text
from welq.engine import Qwen4Engine
from welq.engine.qwen4_engine import EngineNgEmbedding
CK=ROOT+'/exp_opt/exp_opt119/work/welq_qwen4_35b_12gb_v119'; OUT=ROOT+'/exp_opt/exp_opt119/results/partB_engine_parity119.jsonl'
PROMPTS=[[100,200,300,400],[500,600,700,800]]
@torch.no_grad()
def main():
    eng=Qwen4Engine(CK,verbose=False); print('engine loaded',flush=True)
    gens=[]; first_logits=[]
    for prompt in PROMPTS:
        cache=eng.make_cache(64); last=None
        for p,tid in enumerate(prompt):
            _,last=eng.step(tid,p,cache,compute_logits=(p==len(prompt)-1))
        fl=last.clone(); cur=int(last.argmax().item()); out=[cur]
        for k in range(31):
            _,lg=eng.step(cur,len(prompt)+k,cache,compute_logits=True); cur=int(lg.argmax().item()); out.append(cur)
        gens.append(out); first_logits.append(fl.cpu())
    print('engine gens',gens,flush=True)
    del eng; gc.collect(); torch.cuda.empty_cache()
    # reference streaming v119 for prompt+31 generated tokens each
    spec=json.load(open(CK+'/delta_scale_sidecar.json'))
    bm=Qwen4StreamModel(str(BASE),device='cuda:0',dtype=torch.bfloat16,max_layers=1); cfg=bm.config; rot=bm.rotary_emb
    wm=json.load(open(BASE/'model.safetensors.index.json'))['weight_map']
    arr=np.memmap(CK+'/embed_tokens.bin',dtype=np.uint16,mode='r',shape=(248320,2048))
    seqs=[p+g[:31] for p,g in zip(PROMPTS,gens)]
    assert all(len(s)==35 for s in seqs)
    ids=torch.tensor(seqs,dtype=torch.long,device='cuda'); B,T=ids.shape
    emb=torch.from_numpy(np.asarray(arr[seqs]).copy()).view(torch.bfloat16).to('cuda')
    hidden=emb.repeat(1,1,4).contiguous(); am=torch.ones((B,T),dtype=torch.long,device='cuda')
    pos=rot(emb, torch.arange(T,device='cuda').view(1,1,-1).expand(4,B,-1)[1:])
    conv=create_recurrent_attention_mask(config=cfg,inputs_embeds=emb,attention_mask=am,cache=None)
    comp=create_compression_mask(config=cfg,inputs_embeds=emb,attention_mask=am,cache=None)
    ple_ids=ids
    ng=EngineNgEmbedding(CK,device='cuda')
    t0=time.time()
    for L in range(40):
        ld=torch.load(str(CK+f'/layer_{L:02d}.pt'),map_location='cpu',weights_only=False)
        ld=apply_sidecar_to_layer_data(ld,spec,L)
        sd=decode_layer_state_lowmem(ld,device='cuda:0',exp_bs=8)
        layer,_=make_layer_from_sd(cfg,L,sd,None,wm,device='cuda:0')
        if layer.ple is not None: layer.ple.ple_embedding.ngram_embedding=ng
        hidden=layer(hidden,position_embeddings=pos,attention_mask=comp,conv_mask=conv,cache=None,ple_input_ids=ple_ids)
        del layer,sd,ld; gc.collect(); torch.cuda.empty_cache()
        if L%8==7: print('ref layer',L,round(time.time()-t0,1),flush=True)
    fixed=load_fixed_text(CK,device='cuda:0')
    with torch.device('meta'): mixer=Qwen4MoeTextGatedResidual(cfg,use_combine=False)
    miss,unexp=mixer.load_state_dict({k:v for k,v in fixed.items()},strict=False,assign=True); assert not unexp and not miss
    mixed=mixer(hidden).to(torch.bfloat16)
    lm_meta=json.load(open(CK+'/lm_head_meta.json')); Wlm=decode_lm_head_int6(CK,meta=lm_meta,device='cuda:0',dtype=torch.bfloat16)
    recs=[]
    for bi,prompt in enumerate(PROMPTS):
        # target positions 3..34 (32 next-token predictions)
        rows=mixed[bi,3:35,:].to('cuda').to(torch.bfloat16)
        lg=(rows.float() @ Wlm.to(torch.bfloat16).float().t()).float().cpu()
        ref_toks=[int(x) for x in lg.argmax(-1)]
        matches=sum(1 for a,b in zip(ref_toks,gens[bi]) if a==b)
        a=first_logits[bi].float(); b=lg[0].float()
        cos=float((a*b).sum()/(a.norm()*b.norm())); rel=float((a-b).norm()/b.norm())
        rec=dict(kind='partB_engine_parity119', status='FAIL', prompt_tokens=prompt,
                 engine_tokens=gens[bi], reference_tokens=ref_toks,
                 exact_matches=matches, total=32,
                 step0_logit_cos=round(cos,7), step0_logit_rel=round(rel,6),
                 step0_argmax_match=bool(ref_toks[0]==gens[bi][0]))
        recs.append(rec); print('PARITY',bi,rec,flush=True)
    with open(OUT,'a') as f:
        for r in recs: f.write(json.dumps(r,sort_keys=True)+'\n')
if __name__=='__main__': main()
