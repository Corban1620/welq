import sys, argparse, time, torch
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
from welq.eval.qwen4_chat import load_qwen4_tokenizer
V125=ROOT/'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'; V121=ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'
BASE=next((ROOT/'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
TEXT=("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ")*400
@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--ckpt',default='v125'); ap.add_argument('--ntok',type=int,default=2048); ap.add_argument('--chunk',type=int,default=128); ap.add_argument('--kv-dtype',default='fp32'); ap.add_argument('--warm',type=int,default=0)
    args=ap.parse_args(); ck=V125 if args.ckpt=='v125' else V121
    tok=load_qwen4_tokenizer(BASE); ids=tok.encode(TEXT,add_special_tokens=False)[:args.ntok]
    eng=Qwen4Engine(ck,verbose=False,kv_dtype=args.kv_dtype)
    if args.warm:
        for _ in range(args.warm):
            eng.reset_state(); eng.prefill_chunked(ids[:min(64,len(ids))],chunk_size=args.chunk)
    eng.reset_state(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0=time.time(); eng.prefill_chunked(ids,chunk_size=args.chunk); dt=time.time()-t0
    tok_s=len(ids)/dt
    print(f'ckpt {args.ckpt} ntok {len(ids)} chunk {args.chunk} kv {args.kv_dtype} time {dt:.3f}s tok_s {tok_s:.1f} peak_alloc {torch.cuda.max_memory_allocated()/2**30:.3f} peak_res {torch.cuda.max_memory_reserved()/2**30:.3f} argmax {eng.get_argmax()}',flush=True)
if __name__=='__main__': main()
