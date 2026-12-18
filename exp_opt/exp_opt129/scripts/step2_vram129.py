"""exp129 Step 2 VRAM gate: v127 + MTP 1-layer drafter + verify graph at ctx32768 fp8
peak <= 15.2 GiB (full 32K prompt prefill + MTP cache fill)."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'), str(ROOT/'exp_opt/exp_opt129/scripts')]
import torch
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_mtp import Qwen4MTP
from welq.engine.qwen4_spec import Qwen4SpecSession
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

V127=ROOT/'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'
MTP=ROOT/'exp_opt/exp_opt129/work/mtp_welq.pt'
OUT=ROOT/'exp_opt/exp_opt129/results/step2_vram129.jsonl'

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default=str(OUT))
    ap.add_argument('--ctx',type=int,default=32768); ap.add_argument('--draft-k',type=int,default=2)
    args=ap.parse_args(); out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    _ensure_tokenizer_deps(); md=resolve_model_dir(None); tok=load_qwen4_tokenizer(md)
    TEXT=("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: "
          "William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ")*1000
    ids=[int(x) for x in tok.encode(TEXT,add_special_tokens=False)]
    assert len(ids)>=args.ctx; ids=ids[:args.ctx]
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t0=time.time()
    eng=Qwen4Engine(str(V127), max_ctx=args.ctx, kv_dtype='fp8', verbose=False, model_dir=str(md))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    mtp=Qwen4MTP(eng, MTP, max_ctx=args.ctx, kv_mode=1, verbose=False)
    sess=Qwen4SpecSession(eng, mtp, K=args.draft_k, verbose=False)
    load_s=time.time()-t0
    torch.cuda.reset_peak_memory_stats()
    t1=time.perf_counter()
    sess.prefill(ids, chunk_size=256, sync=True)
    prefill_s=time.perf_counter()-t1
    peak_alloc=torch.cuda.max_memory_allocated()/2**30
    peak_res=torch.cuda.max_memory_reserved()/2**30
    # one draft+verify step to include verify graph buffers in working peak
    em, rec = sess.step()
    peak_alloc2=torch.cuda.max_memory_allocated()/2**30
    peak_res2=torch.cuda.max_memory_reserved()/2**30
    mtp_cache_bytes=int(mtp.kcache.numel()*mtp.kcache.element_size()+mtp.vcache.numel()*mtp.vcache.element_size()
                        +mtp.kscale.numel()*2+mtp.vscale.numel()*2)
    rec_out=dict(kind='step2_vram129', ckpt='v127', ctx=args.ctx, kv_dtype='fp8', draft_k=args.draft_k,
                 load_s=round(load_s,2), prefill_s=round(prefill_s,3),
                 peak_alloc_gib=round(peak_alloc,4), peak_reserved_gib=round(peak_res,4),
                 peak_alloc_after_step_gib=round(peak_alloc2,4), peak_reserved_after_step_gib=round(peak_res2,4),
                 mtp_weights_bytes=int(MTP.stat().st_size), mtp_cache_bytes=mtp_cache_bytes,
                 verify_backup_bytes=int(sess.ver.backup_bytes),
                 budget_gib=15.2, pass_vram=bool(max(peak_alloc,peak_alloc2)<=15.2),
                 step_rec=rec)
    print(json.dumps(rec_out,sort_keys=True), flush=True)
    with open(out,'a') as f: f.write(json.dumps(rec_out,sort_keys=True)+'\n')

if __name__=='__main__': main()
