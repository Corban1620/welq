"""exp129 Step 0 baseline (pre-fix): 22-tok TTFT, K=0 decode, 2K/8K prefill, 32K FP8 VRAM on v127/v128."""
import os, sys, time, json, gc, argparse
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'), str(ROOT/'exp_opt/exp_opt129/scripts')]
import torch

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default=str(ROOT/'exp_opt/exp_opt129/results/step0_before129.jsonl'))
    ap.add_argument('--ckpts',default='v127,v128'); ap.add_argument('--mode',default='main,32k')
    args=ap.parse_args()
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    from welq.cli import _ensure_tokenizer_deps
    _ensure_tokenizer_deps(); model_dir=resolve_model_dir(None)
    tok=load_qwen4_tokenizer(model_dir)
    prompt="Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer:"
    ids22=[int(x) for x in tok.encode(prompt, add_special_tokens=False)]
    print('ids22',len(ids22), flush=True)
    TEXT=("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: "
          "William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ")*400
    ids_long=[int(x) for x in tok.encode(TEXT, add_special_tokens=False)]
    ckpts={'v127':ROOT/'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127',
           'v128':ROOT/'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'}
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    if 'main' in args.mode.split(','):
        for name in args.ckpts.split(','):
            ck=ckpts[name]
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); t0=time.time()
            eng=Qwen4Engine(str(ck),max_ctx=8192,kv_dtype='bf16',verbose=False,model_dir=str(model_dir))
            load_s=time.time()-t0
            eng.reset_state(); eng.capture_graph(); eng.reset_state()
            eng.reset_state(); eng.prefill_chunked(ids_long[:2048],chunk_size=256); eng.reset_state()
            ts=[]
            for _ in range(3):
                eng.reset_state(); torch.cuda.synchronize(); t=time.perf_counter()
                eng.prefill_chunked(ids22,chunk_size=256); torch.cuda.synchronize()
                ts.append((time.perf_counter()-t)*1000.0)
            ttft=sorted(ts)[len(ts)//2]
            rec=dict(kind='baseline129', ckpt=name, metric='ttft22', ms=round(ttft,3), samples_ms=[round(x,3) for x in ts],
                     load_s=round(load_s,2), peak_vram_gib=round(torch.cuda.max_memory_allocated()/2**30,4))
            print(json.dumps(rec), flush=True); open(out,'a').write(json.dumps(rec,sort_keys=True)+'\n')
            for ntok in (2048,8192):
                eng.reset_state(); eng.prefill_chunked(ids_long[:min(2048,ntok)],chunk_size=256)
                eng.reset_state(); torch.cuda.synchronize(); t=time.perf_counter()
                eng.prefill_chunked(ids_long[:ntok],chunk_size=256); torch.cuda.synchronize(); dt=time.perf_counter()-t
                rec=dict(kind='baseline129', ckpt=name, metric='prefill', ntok=ntok, chunk=256,
                         tok_s=round(ntok/dt,2), time_s=round(dt,4), peak_vram_gib=round(torch.cuda.max_memory_allocated()/2**30,4))
                print(json.dumps(rec), flush=True); open(out,'a').write(json.dumps(rec,sort_keys=True)+'\n')
            eng.reset_state(); eng.prefill_chunked(ids_long[:128],chunk_size=256)
            for _ in range(8):
                cur=int(eng.get_argmax()); eng.run_token(cur,use_graph=True,sync=True)
            t0=time.perf_counter(); st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True); gpu=0.0
            n=128
            for _ in range(n):
                cur=int(eng.get_argmax()); eng.pre_step(cur); st.record(); eng.graph.replay(); en.record(); torch.cuda.synchronize(); gpu+=st.elapsed_time(en)
            wall=time.perf_counter()-t0
            rec=dict(kind='baseline129', ckpt=name, metric='k0_ctx128', wall_tok_s=round(n/wall,3), gpu_tok_s=round(1000.0*n/gpu,3),
                     gpu_ms=round(gpu/n,4), peak_vram_gib=round(torch.cuda.max_memory_allocated()/2**30,4))
            print(json.dumps(rec), flush=True); open(out,'a').write(json.dumps(rec,sort_keys=True)+'\n')
            del eng; gc.collect(); torch.cuda.empty_cache()
    if '32k' in args.mode.split(','):
        for name in args.ckpts.split(','):
            ck=ckpts[name]
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); t0=time.time()
            eng=Qwen4Engine(str(ck),max_ctx=32768,kv_dtype='fp8',verbose=False,model_dir=str(model_dir))
            load_s=time.time()-t0
            eng.reset_state(); eng.capture_graph(); eng.reset_state()
            torch.cuda.reset_peak_memory_stats()
            eng.reset_state(); torch.cuda.synchronize(); t=time.perf_counter()
            eng.prefill_chunked(ids_long[:32768],chunk_size=256); torch.cuda.synchronize(); pre=time.perf_counter()-t
            peak_alloc=torch.cuda.max_memory_allocated()/2**30; peak_res=torch.cuda.max_memory_reserved()/2**30
            rec=dict(kind='baseline129', ckpt=name, metric='fp8_ctx32768', prefill_s=round(pre,3), prefill_tok_s=round(32768/pre,2),
                     load_s=round(load_s,2), peak_alloc_gib=round(peak_alloc,4), peak_reserved_gib=round(peak_res,4))
            print(json.dumps(rec), flush=True); open(out,'a').write(json.dumps(rec,sort_keys=True)+'\n')
            del eng; gc.collect(); torch.cuda.empty_cache()
    print('BASELINE129 DONE', flush=True)

if __name__=='__main__': main()
