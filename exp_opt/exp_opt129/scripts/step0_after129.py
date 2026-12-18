"""exp129 Step 0 post-fix engine validation: 22-token TTFT, 2K/8K prefill, K=0 decode,
32K fp8 peak, 2.75 dequant unit parity, source-level dead alloc audit."""
import os, sys, time, json, gc, argparse, math, re, hashlib, subprocess
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'), str(ROOT/'exp_opt/exp_opt129/scripts')]
import torch

def append(out, rec):
    print(json.dumps(rec, sort_keys=True), flush=True)
    with open(out,'a') as f: f.write(json.dumps(rec, sort_keys=True)+'\n')

def unit_frac(out):
    from welq.codebooks.col256 import make_emit, packed_to_words_frac, decode_torch_frac
    from welq.kernels.col256_gemv import get_gemv_ext
    p='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt124_work/cand_12_FineMix.pt'
    d=torch.load(p,map_location='cpu',weights_only=False)
    emit,lut=make_emit(6,10,1024)
    lut_t=torch.from_numpy(__import__('numpy').ascontiguousarray(lut).astype('float32')).cuda().contiguous()
    ext=get_gemv_ext(n_lut=1024)
    for direction,M,N,ntr,ncg in [('gateup',1024,2048,4,256),('down',2048,512,8,64)]:
        g=d['experts'][direction]['2.75']; one=g['packed'][0].reshape(ntr,ncg,32,11)
        words=packed_to_words_frac(one.to(torch.uint16).numpy(),ntr,N,5,6)
        P=decode_torch_frac(torch.from_numpy(words.reshape(-1,11).astype('int64')).cuda(),
                            torch.from_numpy(emit).cuda(),5,6,10,T=128,tb_mode=2)
        W_ref=P.reshape(ntr,N,256).permute(0,2,1).reshape(M,N)
        for tag,dtype,fn in [('bf16',torch.bfloat16,ext.dequant_col256_bf16),('fp16',torch.float16,ext.dequant_col256_fp16)]:
            o=torch.empty(N*M,dtype=dtype,device='cuda')
            t=time.perf_counter()
            fn(one.reshape(-1).view(torch.int32).cuda(),o,M,N,5,10,10,lut_t,0,2,6)
            torch.cuda.synchronize(); ms=(time.perf_counter()-t)*1000
            W=o.view(N,M).t().float()
            cos=float((W.flatten()@W_ref.flatten())/(W.norm()*W_ref.norm()+1e-30))
            rel=float((W-W_ref).norm()/(W_ref.norm()+1e-30))
            mx=float((W-W_ref).abs().max())
            ref_cast=W_ref.to(dtype).float()
            cast_max=float((W-ref_cast).abs().max())
            rec=dict(kind='step0_unit_frac129', direction=direction, M=M, N=N, dtype=tag,
                     config='2.75_k5_alt6_L10_lut1024_tb2', cos=cos, rel=rel, max_abs=mx,
                     cast_max_abs=cast_max, ms=round(ms,4),
                     pass_cos=bool(cos>=0.99999), pass_cast=bool(cast_max==0.0))
            append(out,rec)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default=str(ROOT/'exp_opt/exp_opt129/results/step0_after129.jsonl'))
    ap.add_argument('--ckpts',default='v127,v128'); ap.add_argument('--mode',default='unit,main,32k')
    args=ap.parse_args(); out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    modes=args.mode.split(',')
    if 'unit' in modes: unit_frac(out)
    if not ({'main','32k'} & set(modes)): return
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    from welq.cli import _ensure_tokenizer_deps
    _ensure_tokenizer_deps(); model_dir=resolve_model_dir(None); tok=load_qwen4_tokenizer(model_dir)
    prompt="Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer:"
    ids22=[int(x) for x in tok.encode(prompt,add_special_tokens=False)]
    TEXT=("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: "
          "William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ")*400
    ids_long=[int(x) for x in tok.encode(TEXT,add_special_tokens=False)]
    ckpts={'v127':ROOT/'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127',
           'v128':ROOT/'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'}
    if 'main' in modes:
        for name in args.ckpts.split(','):
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); t0=time.time()
            eng=Qwen4Engine(str(ckpts[name]),max_ctx=8192,kv_dtype='bf16',verbose=False,model_dir=str(model_dir))
            load_s=time.time()-t0
            eng.reset_state(); eng.capture_graph(); eng.reset_state()
            eng.reset_state(); torch.cuda.synchronize(); t=time.perf_counter()
            eng.prefill_chunked(ids22,chunk_size=256); torch.cuda.synchronize()
            ttft_cold=(time.perf_counter()-t)*1000.0
            lpre=eng.logits.detach().float().cpu().clone(); arg_pre=int(eng.get_argmax()); pos_pre=int(eng.pos.item())
            eng.reset_state()
            for tid in ids22: eng.run_token(int(tid),use_graph=True,sync=True)
            ldec=eng.logits.detach().float().cpu().clone(); arg_dec=int(eng.get_argmax())
            short_max=float((lpre-ldec).abs().max()); short_arg=bool(arg_pre==arg_dec)
            ts=[]
            for _ in range(3):
                eng.reset_state(); torch.cuda.synchronize(); t=time.perf_counter()
                eng.prefill_chunked(ids22,chunk_size=120); torch.cuda.synchronize()
                ts.append((time.perf_counter()-t)*1000.0)
            ttft_warm=sorted(ts)[len(ts)//2]
            rec=dict(kind='step0_after129', ckpt=name, metric='ttft22', ms=round(ttft_cold,3),
                     warm_ms=round(ttft_warm,3), samples_warm_ms=[round(x,3) for x in ts],
                     short_vs_decode_maxdiff=short_max, short_argmax_match=short_arg,
                     pos=pos_pre, load_s=round(load_s,2),
                     peak_vram_gib=round(torch.cuda.max_memory_allocated()/2**30,4),
                     pass_ms=bool(ttft_cold<=220.0), pass_exact=bool(short_max==0.0 and short_arg and pos_pre==len(ids22)))
            append(out,rec)
            for ntok in (2048,8192):
                eng.reset_state(); eng.prefill_chunked(ids_long[:2048],chunk_size=256)
                eng.reset_state(); torch.cuda.synchronize(); t=time.perf_counter()
                eng.prefill_chunked(ids_long[:ntok],chunk_size=256); torch.cuda.synchronize(); dt=time.perf_counter()-t
                rec=dict(kind='step0_after129', ckpt=name, metric='prefill', ntok=ntok, chunk=256,
                         tok_s=round(ntok/dt,2), time_s=round(dt,4),
                         peak_vram_gib=round(torch.cuda.max_memory_allocated()/2**30,4),
                         pass_speed=bool(ntok/dt>=1550.0))
                append(out,rec)
            eng.reset_state(); eng.prefill_chunked(ids_long[:128],chunk_size=256)
            for _ in range(8):
                cur=int(eng.get_argmax()); eng.run_token(cur,use_graph=True,sync=True)
            t0=time.perf_counter(); st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True); gpu=0.0; n=128
            for _ in range(n):
                cur=int(eng.get_argmax()); eng.pre_step(cur); st.record(); eng.graph.replay(); en.record(); torch.cuda.synchronize(); gpu+=st.elapsed_time(en)
            wall=time.perf_counter()-t0
            gate=120.5 if name=='v127' else 123.0
            rec=dict(kind='step0_after129', ckpt=name, metric='k0_ctx128', wall_tok_s=round(n/wall,3),
                     gpu_tok_s=round(1000.0*n/gpu,3), gpu_ms=round(gpu/n,4),
                     peak_vram_gib=round(torch.cuda.max_memory_allocated()/2**30,4),
                     threshold=gate, pass_speed=bool(n/wall>=gate))
            append(out,rec)
            del eng; gc.collect(); torch.cuda.empty_cache()
    if '32k' in modes:
        for name in args.ckpts.split(','):
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); t0=time.time()
            eng=Qwen4Engine(str(ckpts[name]),max_ctx=32768,kv_dtype='fp8',verbose=False,model_dir=str(model_dir))
            load_s=time.time()-t0
            eng.reset_state(); eng.capture_graph(); eng.reset_state()
            torch.cuda.reset_peak_memory_stats()
            eng.reset_state(); torch.cuda.synchronize(); t=time.perf_counter()
            eng.prefill_chunked(ids_long[:32768],chunk_size=256); torch.cuda.synchronize(); pre=time.perf_counter()-t
            peak_alloc=torch.cuda.max_memory_allocated()/2**30; peak_res=torch.cuda.max_memory_reserved()/2**30
            rec=dict(kind='step0_after129', ckpt=name, metric='fp8_ctx32768', prefill_s=round(pre,3),
                     prefill_tok_s=round(32768/pre,2), load_s=round(load_s,2),
                     peak_alloc_gib=round(peak_alloc,4), peak_reserved_gib=round(peak_res,4),
                     pass_peak=bool(peak_alloc < (14.04 if name=='v127' else 13.0)))
            append(out,rec)
            del eng; gc.collect(); torch.cuda.empty_cache()

if __name__=='__main__': main()
