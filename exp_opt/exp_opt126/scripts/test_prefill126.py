import sys, argparse, time, torch, math
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
from welq.eval.qwen4_chat import load_qwen4_tokenizer
V125=ROOT/'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'
V121=ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'
BASE=next((ROOT/'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
TEXT=("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ")*400

def cmp(a,b):
    a=a.float().reshape(-1).cpu(); b=b.float().reshape(-1).cpu()
    return float((a@b)/(a.norm()*b.norm()+1e-30)), float((a-b).norm()/(b.norm()+1e-30)), float((a-b).abs().max())

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--ckpt',default='v125'); ap.add_argument('--ntok',type=int,default=8); ap.add_argument('--chunk',type=int,default=128); ap.add_argument('--gen',type=int,default=4); ap.add_argument('--kv-dtype',default='fp32')
    args=ap.parse_args()
    ck=V125 if args.ckpt=='v125' else V121
    tok=load_qwen4_tokenizer(BASE); ids=tok.encode(TEXT,add_special_tokens=False)[:args.ntok]
    print('tokens',len(ids),flush=True)
    t0=time.time(); eng=Qwen4Engine(ck,verbose=False,kv_dtype=args.kv_dtype); print('load',round(time.time()-t0,2),flush=True)
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    # decode reference
    for tid in ids: eng.run_token(tid,use_graph=True,sync=True)
    logits_dec=eng.logits.detach().float().clone(); arg_dec=int(eng.get_argmax())
    h_dec=eng.h.detach().float().clone()
    gens_dec=[]
    for _ in range(args.gen):
        cur=int(eng.get_argmax()); gens_dec.append(cur); eng.run_token(cur,use_graph=True,sync=True)
    # prefill fresh
    eng.reset_state()
    t0=time.time(); eng.prefill_chunked(ids,chunk_size=args.chunk); pre_s=time.time()-t0
    logits_pre=eng.logits.detach().float().clone(); arg_pre=int(eng.get_argmax())
    h_pre=eng.h.detach().float().clone()
    co,re,mx=cmp(logits_pre,logits_dec)
    print(f'prefill {pre_s:.3f}s logits cos {co:.9f} rel {re:.6f} max {mx:.6f} arg_dec {arg_dec} arg_pre {arg_pre} h_rel {float((h_pre-h_dec).norm()/(h_dec.norm()+1e-30)):.6f}',flush=True)
    gens_pre=[]
    for _ in range(args.gen):
        cur=int(eng.get_argmax()); gens_pre.append(cur); eng.run_token(cur,use_graph=True,sync=True)
    print('gen_dec',gens_dec,'gen_pre',gens_pre,'match',sum(a==b for a,b in zip(gens_dec,gens_pre)),'/',args.gen,flush=True)
if __name__=='__main__': main()
