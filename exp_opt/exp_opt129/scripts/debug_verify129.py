import os,sys,time,json,torch
ROOT='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3'
sys.path[:0]=[ROOT,ROOT+'/exp_opt/exp_opt115/work/pydeps']
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_verify import Qwen4Verify
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps
_ensure_tokenizer_deps(); md=resolve_model_dir(None); tok=load_qwen4_tokenizer(md)
prompt="Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer:"
ids=[int(x) for x in tok.encode(prompt,add_special_tokens=False)]
V128=ROOT+'/exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'
eng=Qwen4Engine(V128,max_ctx=8192,kv_dtype='bf16',verbose=False,model_dir=str(md))
eng.reset_state(); eng.capture_graph(); eng.reset_state()
ver=Qwen4Verify(eng,3,verbose=True); ver.capture_graph()
eng.reset_state(); eng.prefill_chunked(ids,chunk_size=256)
seq=[]; ref_logits=[]
cur=int(eng.get_argmax())
for i in range(6):
    seq.append(cur)
    eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
    ref_logits.append(eng.logits.detach().clone())
    cur=int(eng.get_argmax())
print('seq',seq,'cur_after6',cur,flush=True)
eng.reset_state(); eng.prefill_chunked(ids,chunk_size=256)
hpre=eng.h.detach().clone()
toks=seq[:3]
r=ver.verify(toks)
print('verify result', {k:v for k,v in r.items() if k!='logits_argmax'}, 'argmax', r['logits_argmax'], flush=True)
for t in range(3):
    d=(ver.logits_m[t]-ref_logits[t]).abs()
    a=ver.logits_m[t]; b=ref_logits[t]
    print('tok',t,'argmax',int(a.argmax()),'ref',int(b.argmax()),'cos',float((a@b)/(a.norm()*b.norm())),'maxdiff',float(d.max()),flush=True)
# primitive tests
lay=eng.layers[3]
print('layer3 type',lay['type'],flush=True)
M=3; ext=eng.ext
h_m=torch.randn(M,8192,device='cuda')*0.5
ver.h_m.copy_(h_m)
ext.hc_prep_multi(ver.h_m,lay['attn_hc']['norm'],lay['attn_hc']['down'],lay['attn_hc']['up'],eng.signs[2048],
                  ver.hc_normed_m,ver.hc_w_m,ver.hc_up_m,ver.mixed_m,ver.xrot_m,ver.inj_m,ver.npart_m,ver.bar_count,ver.bar_gen,M,1,eng.eps)
torch.cuda.synchronize()
outs=[]
for t in range(M):
    eng.h.copy_(h_m[t]); eng._hc_prep(lay['attn_hc'],eng.mixed,eng.inj); torch.cuda.synchronize()
    outs.append((eng.mixed.clone(),eng.xrot_mixed.clone(),eng.inj.clone()))
print('hc mixed diff',max(float((ver.mixed_m[t]-outs[t][0]).abs().max()) for t in range(M)),
      'xrot diff',max(float((ver.xrot_m[t]-outs[t][1]).abs().max()) for t in range(M)),
      'inj diff',max(float((ver.inj_m[t]-outs[t][2]).abs().max()) for t in range(M)),flush=True)
# dense_mr test using dense_multi3 with k/v zero matrices? Use q_proj matrix and two small ones with zero su/dout; easier use ext.dense_kernel then dense_epi2
dm=lay['q_proj']; xrot=torch.randn(M,2048,device='cuda')*0.1
ext.dense_mr(dm['packed'],dm['su'],xrot,dm['sv'],ver.part_buf,eng.lut10,dm['M'],dm['N'],dm['sk'],M)
ext.dense_epilogue_mr(ver.part_buf,dm['su'],eng.signs[dm['M']],ver.qproj_m,dm['M'],dm['sk'],M)
torch.cuda.synchronize()
ref_y=torch.empty(M,dm['M'],device='cuda')
for t in range(M):
    # dense_kernel sk=16 writes part; pass part slice as separate contiguous? use part_o? part_o size2048*16 small; need 8192*16; reuse ver.part_buf[t] contiguous? shape [16,8192]
    pbuf=torch.empty(16*dm['M'],device='cuda')
    ext.dense_kernel(dm['packed'],dm['su'],xrot[t],dm['sv'],eng.signs[dm['M']],ref_y[t],pbuf,dm['M'],dm['N'],dm['sk'],eng.lut10,2)
    ext.dense_epi_addinj # no; use dense_epi2 with dummy second
    y1=torch.empty(512,device='cuda'); su1=dm['su'][:512]; d1=eng.signs[512]; p1=torch.zeros(16*512,device='cuda')
    ext.dense_epi2(pbuf,dm['su'],eng.signs[dm['M']],ref_y[t],dm['M'],16,p1,su1,d1,y1,512,16)
torch.cuda.synchronize()
print('dense_mr maxdiff',max(float((ver.qproj_m[t]-ref_y[t]).abs().max()) for t in range(M)),flush=True)
# lmhead mr vs lmhead fast from same xrot
xrot2=torch.randn(M,2048,device='cuda')*0.1
ext.lmhead_int6_mr(eng.lm_payload,eng.lm_scales,xrot2,ver.logits_m,ver.argmax_m,ver.pv_m,ver.pi_m,eng.V,1024,M)
torch.cuda.synchronize()
ref_l=[]
for t in range(M):
    ref=torch.empty(eng.V,device='cuda')
    ext.lmhead_int6_fast(eng.lm_payload,eng.lm_scales,xrot2[t],ref,eng.V,1024,ver.pv_m[t],ver.pi_m[t])
    ref_l.append(ref)
torch.cuda.synchronize()
print('lmhead mr maxdiff',max(float((ver.logits_m[t]-ref_l[t]).abs().max()) for t in range(M)),
      'arg',ver.argmax_m.tolist(),'refarg',[int(x.argmax()) for x in ref_l],flush=True)
