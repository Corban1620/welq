"""exp119 Part B live engine benchmark/parity/sample (honest partial hybrid engine)."""
from __future__ import annotations
import sys, os, json, time, math, argparse, torch
ROOT='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3'
sys.path.insert(0,ROOT); sys.path.insert(0,ROOT+'/exp_opt/exp_opt119/scripts'); sys.path.insert(0,ROOT+'/exp_opt/exp_opt118/scripts'); sys.path.insert(0,ROOT+'/exp_opt/exp_opt117/scripts')
from welq.engine import Qwen4Engine, V119, V118
from welq.eval.qwen4_chat import load_qwen4_tokenizer
MIA=Path=__import__('pathlib').Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-12GB')
OUT='exp_opt/exp_opt119/results/partB_engine119.jsonl'

def main():
    tok=load_qwen4_tokenizer(MIA, extra_deps=None)
    t0=time.time(); eng=Qwen4Engine(V119, verbose=True); load_s=time.time()-t0
    peak_load=torch.cuda.max_memory_allocated()/2**30
    print('loaded',load_s,'peak',peak_load,flush=True)
    text=("The quick brown fox jumps over the lazy dog while a precise engineering benchmark "
          "records every token latency across the long formatted prompt stream. ")
    ids=tok.encode(text*300, add_special_tokens=False)
    print('prompt tokens available',len(ids),flush=True)
    # sample parity/coherence at short prompt
    prompt=ids[:64]
    torch.cuda.synchronize(); ts=time.time()
    out,extra=eng.generate_greedy(prompt,max_new=32,max_len=64+32+4)
    torch.cuda.synchronize(); wall=time.time()-ts
    sample=tok.decode(out)
    print('sample 32:',repr(sample),'wall',round(wall,2),flush=True)
    # micro component timings on engine step
    cache=eng.make_cache(128+128+8)
    for p,tid in enumerate(prompt[:8]):
        eng.step(tid,p,cache,compute_logits=False)
    torch.cuda.synchronize(); t=time.time()
    for i in range(3): eng.step(prompt[0],8+i,cache,compute_logits=True)
    torch.cuda.synchronize(); step_ms=(time.time()-t)/3*1e3
    # lmhead alone
    x=torch.randn(2048,dtype=torch.float32,device='cuda'); xrot=torch.empty_like(x); logits=torch.empty(eng.V,dtype=torch.float32,device='cuda')
    ext=eng.get_engine_ext() if hasattr(eng,'get_engine_ext') else None
    from welq.engine.qwen4_engine import get_engine_ext
    ext=get_engine_ext()
    for _ in range(5): ext.prewht(x,eng.lm_din,xrot,2048); ext.lmhead_int6(eng.lm_payload,eng.lm_scales,xrot,logits,eng.V,eng.Hdim)
    torch.cuda.synchronize(); t=time.time()
    for _ in range(20): ext.prewht(x,eng.lm_din,xrot,2048); ext.lmhead_int6(eng.lm_payload,eng.lm_scales,xrot,logits,eng.V,eng.Hdim)
    torch.cuda.synchronize(); lm_ms=(time.time()-t)/20*1e3
    # component single layer micros
    l0=eng.layers[0]
    xin=torch.randn(2048,dtype=torch.bfloat16,device='cuda')
    with torch.no_grad():
      for _ in range(3): l0.linear_attn.in_proj_qkv(xin)
      torch.cuda.synchronize(); t=time.time()
      for _ in range(20): l0.linear_attn.in_proj_qkv(xin)
      torch.cuda.synchronize(); dense_ms=(time.time()-t)/20*1e3
      xm=torch.randn((1,2048),dtype=torch.bfloat16,device='cuda'); sel=torch.arange(8,device='cuda').expand(1,8).contiguous(); wts=torch.softmax(torch.randn(1,8,device='cuda'),-1)
      for _ in range(2): l0.mlp.experts(xm,sel,wts)
      torch.cuda.synchronize(); t=time.time()
      for _ in range(5): l0.mlp.experts(xm,sel,wts)
      torch.cuda.synchronize(); moe_ms=(time.time()-t)/5*1e3
      ng=eng.layers[1].ple.ple_embedding.ngram_embedding
      ngids=torch.arange(16,dtype=torch.long,device='cuda').reshape(1,1,16)
      for _ in range(2): ng(ngids)
      torch.cuda.synchronize(); t=time.time()
      for _ in range(20): ng(ngids)
      torch.cuda.synchronize(); eng_ms=(time.time()-t)/20*1e3
    # ctx128 benchmark: prefill 128 tokens then heated 128 generated tokens
    ctx=128; cache=eng.make_cache(ctx+128+8)
    torch.cuda.synchronize(); t=time.time()
    last_logits=None
    for p in range(ctx):
        _,last_logits=eng.step(int(ids[p]),p,cache,compute_logits=(p==ctx-1))
    torch.cuda.synchronize(); prefill_s=time.time()-t
    torch.cuda.reset_peak_memory_stats()
    cur=int(last_logits.argmax().item()); n=0; tf=None; ts=time.time()
    for k in range(128):
        if k==0: tok_cur=cur
        else:
            _,lg=eng.step(cur,ctx+k-1,cache,compute_logits=True); cur=int(lg.argmax().item())
        n+=1
        if tf is None: tf=time.time()
    torch.cuda.synchronize(); te=time.time(); peak=torch.cuda.max_memory_allocated()/2**30
    toks=n/max(1e-9,te-tf); ms=1000.0/toks
    rec=dict(kind='partB_engine119', status='honest_partial_hybrid', ckpt=str(V119),
             load_s=round(load_s,2), peak_load_vram_gib=round(float(peak_load),3),
             ctx=ctx, prefill_tokens=ctx, prefill_s=round(prefill_s,2), generated_tokens=n,
             decode_wall_s=round(te-ts,3), heated_tok_s=round(toks,3), ms_per_tok=round(ms,3),
             peak_vram_gib=round(float(peak),3),
             step_ms=round(step_ms,3), lmhead_ms=round(lm_ms,3),
             lmhead_payload_gb_s=round(381419520/(lm_ms/1e3)/1e9,2),
             dense_in_proj_qkv_ms=round(dense_ms,3), moe_experts_one_layer_ms=round(moe_ms,3),
             engram_host_decode_ms=round(eng_ms,3), sample_decode=tok.decode(out),
             sample_token_ids=out, sample_wall_s=round(wall,3), engine_type='hybrid HF layer eager + packed dense/MoE + INT6 kernel; no CUDA graph')
    with open(OUT,'a') as f: f.write(json.dumps(rec,sort_keys=True)+'\n')
    print(json.dumps(rec,indent=1,sort_keys=True))
if __name__=='__main__': main()
