"""exp129 Step 1c: native HIP MTP unit parity vs BF16 HF-style MTP reference on 32 real
decode steps (v128 trunk), logit cos >= 0.995, top-1 agreement and ms/draft timing."""
from __future__ import annotations
import os, sys, json, time, gc, math, argparse
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'), str(ROOT/'exp_opt/exp_opt129/scripts')]
import torch
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_mtp import Qwen4MTP
from mtp_ref129 import MTPRef
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

V128=ROOT/'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'
MTP=ROOT/'exp_opt/exp_opt129/work/mtp_welq.pt'
OUT=ROOT/'exp_opt/exp_opt129/results/step1_mtp_parity129.jsonl'
BUDGET=455_178_792


def fwht2048(x):
    y=x.float().reshape(1,2048)
    h=1
    while h<2048:
        y=y.reshape(-1,2048//(2*h),2,h)
        a=y[:,:,0,:]; b=y[:,:,1,:]
        y=torch.stack((a+b,a-b),dim=2).reshape(1,2048)
        h*=2
    return y.reshape(2048)


def lm_xrot_from_mixed(mixed, signs=None):
    # engine final mixer calls hc_mix_prewht with empty din (no signs) -> FWHT(mixed)/sqrt(2048)
    x=mixed.float().reshape(2048)
    return fwht2048(x)*(2048.0**-0.5)


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',type=int,default=32)
    ap.add_argument('--out',default=str(OUT))
    ap.add_argument('--mtp',default=str(MTP))
    ap.add_argument('--ckpt',default=str(V128))
    args=ap.parse_args()
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    mp=Path(args.mtp); assert mp.exists(), mp
    fsz=mp.stat().st_size; assert fsz<=BUDGET,(fsz,BUDGET)
    _ensure_tokenizer_deps(); md=resolve_model_dir(str(args.ckpt), None)
    tok=load_qwen4_tokenizer(md)
    prompt="Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer:"
    ids=[int(x) for x in tok.encode(prompt,add_special_tokens=False)]
    eng=Qwen4Engine(args.ckpt, max_ctx=8192, kv_dtype='fp8', verbose=False, model_dir=str(md))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    eng.prefill_chunked(ids, chunk_size=256)
    torch.cuda.synchronize()
    mtp=Qwen4MTP(eng, mp, max_ctx=8192, kv_mode=1, verbose=True)
    mtp.capture_graph(); mtp.reset_state()
    ref=MTPRef(dtype=torch.bfloat16, device='cuda:0', with_embed=False, with_lm_head=False)
    cache={'k':None,'v':None}
    ref_logits=torch.empty(eng.V,dtype=torch.float32,device='cuda:0')
    ref_pv=torch.empty(8192,dtype=torch.float32,device='cuda:0'); ref_pi=torch.empty(8192,dtype=torch.int32,device='cuda:0')
    ref_arg=torch.zeros(1,dtype=torch.int32,device='cuda:0')
    coss=[]; mixed_coss=[]; agrees=0; native_args=[]; ref_args=[]; steps=[]; t0=time.time()
    for j in range(args.steps):
        next_tok=int(eng.get_argmax())
        h_now=eng.h.detach().clone().reshape(1,8192)  # [1,8192] trunk pre-collapse stack for last processed token
        mtp.set_target_hidden(h_now); mtp.set_token(next_tok)
        mtp.graph.replay(); torch.cuda.synchronize()
        l_nat=mtp.logits.detach().float().cpu().clone(); arg_n=int(mtp.argmax_out.item())
        # BF16 reference: feed same target stack + embedding of next token
        emb=eng.embed[next_tok].view(torch.bfloat16).reshape(1,2048)
        rout=ref.forward(h_now, input_emb=emb, pos_start=j, past_kv=cache, capture=None)
        cache['k']=rout['kv']['k']; cache['v']=rout['kv']['v']
        mixed_ref=rout['mixed'][0].float()
        # compare final mixed directly (undo nothing: native stores self.final_mixed)
        mc=float((mixed_ref.flatten()@mtp.final_mixed.detach().float().flatten()) /
                 (mixed_ref.flatten().norm()*mtp.final_mixed.detach().float().norm()+1e-30))
        xrot=lm_xrot_from_mixed(mixed_ref, eng.signs[2048])
        eng.ext.lmhead_int6_fast(eng.lm_payload, eng.lm_scales, xrot, ref_logits, eng.V, 1024, ref_pv, ref_pi)
        eng.ext.argmax_warps_fin(ref_pv, ref_pi, 8192, ref_arg)
        torch.cuda.synchronize()
        l_ref=ref_logits.detach().float().cpu().clone(); arg_r=int(ref_arg.item())
        cos=float((l_nat@l_ref)/(l_nat.norm()*l_ref.norm()+1e-30))
        agree=(arg_n==arg_r)
        agrees+=int(agree); coss.append(cos); mixed_coss.append(mc); native_args.append(arg_n); ref_args.append(arg_r)
        steps.append(dict(step=j, token_in=next_tok, native_arg=arg_n, ref_arg=arg_r, agree=bool(agree),
                          logit_cos=cos, mixed_cos=mc))
        if j<args.steps-1:
            # advance real trunk by the next token (the token consumed by MTP input)
            eng.pre_step(next_tok); eng.graph.replay(); torch.cuda.synchronize()
        if (j+1)%8==0:
            print(f'[mtp134 parity] {j+1}/{args.steps} cos {cos:.6f} min {min(coss):.6f} top1 {agrees}/{j+1} wall {time.time()-t0:.1f}s', flush=True)
    # ---- ms/draft timing: heated single-step graph replay (fixed inputs, pos advances) ----
    # long warmup so GPU memory/SM clocks reach steady state before timing
    mtp.reset_state(); mtp.set_target_hidden(h_now); mtp.set_token(0)
    for _ in range(256): mtp.graph.replay()
    torch.cuda.synchronize()
    n=128; mtp.reset_state(); mtp.set_target_hidden(h_now); mtp.set_token(0)
    st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
    tw=time.perf_counter(); st.record()
    for _ in range(n): mtp.graph.replay()
    en.record(); torch.cuda.synchronize(); wall=(time.perf_counter()-tw)*1000.0
    gpu=st.elapsed_time(en)
    # single-step wall with sync per draft
    mtp.reset_state(); mtp.set_target_hidden(h_now); mtp.set_token(0)
    ts=[]
    for _ in range(16):
        mtp.set_token(0); torch.cuda.synchronize(); t=time.perf_counter()
        mtp.graph.replay(); torch.cuda.synchronize(); ts.append((time.perf_counter()-t)*1000.0)
    sync_ms=sorted(ts)[len(ts)//2]
    # verify lmhead_fast2 bit-exact with the K=0 lmhead on the real final xrot
    lchk1=torch.empty(eng.V,dtype=torch.float32,device='cuda:0'); lchk2=torch.empty_like(lchk1)
    eng.ext.lmhead_int6_fast(eng.lm_payload,eng.lm_scales,mtp.lm_xrot,lchk1,eng.V,1024,eng.argmax_pv,eng.argmax_pi)
    eng.ext.lmhead_int6_fast2(eng.lm_payload,eng.lm_scales,mtp.lm_xrot,lchk2,eng.V,1024,eng.argmax_pv,eng.argmax_pi)
    torch.cuda.synchronize()
    lmdiff=float((lchk1-lchk2).abs().max())
    rec=dict(kind='mtp_parity129', ckpt=str(Path(args.ckpt).relative_to(ROOT)), n_steps=int(args.steps),
             lmhead_fast2_maxdiff=lmdiff,
             mtp_path=str(mp.relative_to(ROOT)), mtp_file_bytes=int(fsz), budget_bytes=BUDGET,
             logit_cos_min=float(min(coss)), logit_cos_mean=float(sum(coss)/len(coss)),
             mixed_cos_min=float(min(mixed_coss)), mixed_cos_mean=float(sum(mixed_coss)/len(mixed_coss)),
             top1_agreement=agrees, top1_total=int(args.steps),
             top1_agreement_pct=100.0*agrees/args.steps,
             pass_cos=bool(min(coss)>=0.995),
             graph_gpu_ms_per_draft=round(gpu/n,4), graph_wall_ms_per_draft=round(wall/n,4),
             sync_wall_ms_per_draft=round(sync_ms,3),
             pass_speed=bool(gpu/n <= 0.85),
             native_args=native_args, ref_args=ref_args, steps=steps,
             wall_s=round(time.time()-t0,2), peak_vram_gib=round(torch.cuda.max_memory_allocated()/2**30,4))
    print(json.dumps({k:v for k,v in rec.items() if k!='steps'}, sort_keys=True), flush=True)
    with open(out,'a') as f: f.write(json.dumps(rec, sort_keys=True)+'\n')

if __name__=='__main__': main()
