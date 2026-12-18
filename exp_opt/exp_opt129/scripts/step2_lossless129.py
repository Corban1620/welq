"""exp129 Step 2 lossless gate: 3 workload prompts x 128 greedy tokens x K=1/2/3
= 384/384 exact matches vs K=0 on BOTH v127 and v128."""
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
V128=ROOT/'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'
MTP=ROOT/'exp_opt/exp_opt129/work/mtp_welq.pt'
OUT=ROOT/'exp_opt/exp_opt129/results/step2_lossless129.jsonl'
PROMPTS={
 'coding_python_rust': "Write a Python function that returns the longest increasing subsequence of an integer list, then write the equivalent Rust implementation using binary search. Include concise comments.",
 'json_tool_call': "You are an API assistant. Generate a JSON array of twelve tool calls named get_weather for cities Paris, London, Tokyo and Rome, with fields city and units. Output only JSON.",
 'general_qa': "Explain in clear detail why the Roman Republic transformed into the Roman Empire, discussing the roles of Marius, Sulla, Pompey, Caesar and Augustus.",
}

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default=str(OUT))
    ap.add_argument('--tokens',type=int,default=128)
    ap.add_argument('--ckpts',default='v127,v128')
    args=ap.parse_args(); out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    _ensure_tokenizer_deps(); md=resolve_model_dir(None); tok=load_qwen4_tokenizer(md)
    prompts={k:[int(x) for x in tok.encode(v,add_special_tokens=False)] for k,v in PROMPTS.items()}
    ckpts={'v127':V127,'v128':V128}
    for name in args.ckpts.split(','):
        ck=ckpts[name]
        t0=time.time()
        eng=Qwen4Engine(str(ck), max_ctx=8192, kv_dtype='bf16', verbose=False, model_dir=str(md))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        print(f'[lossless129] {name} loaded {time.time()-t0:.1f}s', flush=True)
        # reference greedy sequences per prompt (K=0)
        refs={}
        for pname, ids in prompts.items():
            eng.reset_state(); eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
            seq=[]; cur=int(eng.get_argmax())
            for _ in range(args.tokens):
                seq.append(cur)
                eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize(); cur=int(eng.get_argmax())
            refs[pname]=seq
        mtp=Qwen4MTP(eng, MTP, max_ctx=8192, kv_mode=1, verbose=False)
        for K in (1,2,3):
            sess=Qwen4SpecSession(eng, mtp, K=K, verbose=False)
            total=0; match=0; per={}
            for pname, ids in prompts.items():
                sess.prefill(ids, chunk_size=256, sync=True)
                s0=len(sess.stats)
                gen, _ = sess.generate(args.tokens)
                stats=sess.stats[s0:]
                ref=refs[pname]
                m=sum(int(a==b) for a,b in zip(gen,ref))
                per[pname]=dict(tokens=len(gen), match=m, pass_exact=bool(m==len(ref)),
                                rounds=len(stats), accepted=sum(s['accepted_drafts'] for s in stats),
                                rollback_rounds=sum(1 for s in stats if s['rollback']))
                total+=len(ref); match+=m
            rec=dict(kind='step2_lossless129', ckpt=name, K=K, tokens_per_prompt=args.tokens,
                     total_tokens=total, match_tokens=match, pass_384=bool(match==total and total==384),
                     per_prompt=per, mtp_path=str(MTP.relative_to(ROOT)))
            print(json.dumps(rec, sort_keys=True), flush=True)
            with open(out,'a') as f: f.write(json.dumps(rec, sort_keys=True)+'\n')
            del sess; gc.collect(); torch.cuda.empty_cache()
        del mtp, eng; gc.collect(); torch.cuda.empty_cache()

if __name__=='__main__': main()
