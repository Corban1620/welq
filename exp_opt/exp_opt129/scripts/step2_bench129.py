"""exp129 Step 2 heated speculative benchmarks: ctx128/2048, K=0/1/2/3 on v127 and v128,
3 workloads (coding, JSON/tool call, general Q&A), reporting tau, acceptance %, draft/
verify/rollback ms, effective tok/s, speedup vs K=0 and Mia EXL3."""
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
OUT=ROOT/'exp_opt/exp_opt129/results/step2_bench129.jsonl'
PROMPTS={
 'coding': "Write a Python function that returns the longest increasing subsequence of an integer list, then write the equivalent Rust implementation using binary search. Include concise comments and example calls.",
 'json_tool': "You are an API assistant. Generate a JSON array of twelve tool calls named get_weather for cities Paris, London, Tokyo and Rome, with fields city and units. Output only JSON and nothing else.",
 'general': "Explain in clear detail why the Roman Republic transformed into the Roman Empire, discussing the roles of Marius, Sulla, Pompey, Caesar and Augustus in the political and military changes.",
}
FILLER="The quick brown fox jumps over the lazy dog while noting historical facts and technical details in a steady prose style. "

def make_ctx(tok, prompt, ctx):
    p=[int(x) for x in tok.encode(prompt,add_special_tokens=False)]
    if len(p)>=ctx:
        return p[:ctx]
    filler=[int(x) for x in tok.encode(FILLER,add_special_tokens=False)]
    need=ctx-len(p); f=[]
    while len(f)<need:
        f.extend(filler)
    return f[:need]+p

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default=str(OUT))
    ap.add_argument('--ckpts',default='v127,v128'); ap.add_argument('--ctxs',default='128,2048')
    ap.add_argument('--ks',default='0,1,2,3'); ap.add_argument('--gen',type=int,default=96)
    args=ap.parse_args(); out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    _ensure_tokenizer_deps(); md=resolve_model_dir(None); tok=load_qwen4_tokenizer(md)
    ckpts={'v127':V127,'v128':V128}
    ctxs=[int(x) for x in args.ctxs.split(',')]
    ks=[int(x) for x in args.ks.split(',')]
    inputs={ (pname,ctx): make_ctx(tok,prompt,ctx) for pname,prompt in PROMPTS.items() for ctx in ctxs }
    for name in args.ckpts.split(','):
        ck=ckpts[name]
        t0=time.time()
        eng=Qwen4Engine(str(ck), max_ctx=8192, kv_dtype='bf16', verbose=False, model_dir=str(md))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        print(f'[bench129] {name} loaded {time.time()-t0:.1f}s', flush=True)
        for K in ks:
            mtp=None; sess=None
            if K>0:
                mtp=Qwen4MTP(eng, MTP, max_ctx=8192, kv_mode=1, verbose=False)
                sess=Qwen4SpecSession(eng, mtp, K=K, verbose=False)
            for ctx in ctxs:
                for pname in PROMPTS:
                    ids=inputs[(pname,ctx)]
                    warm=16; n=args.gen
                    if K==0:
                        eng.reset_state(); eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
                        cur=int(eng.get_argmax())
                        for _ in range(warm):
                            eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize(); cur=int(eng.get_argmax())
                        emitted=0; t_wall=time.perf_counter(); t_gpu=0.0
                        st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
                        for _ in range(n):
                            # emulate normal loop wall with sync per token
                            ts=time.perf_counter(); eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
                            t_gpu += (time.perf_counter()-ts)
                            cur=int(eng.get_argmax()); emitted+=1
                        wall=time.perf_counter()-t_wall
                        rec=dict(kind='step2_bench129', ckpt=name, K=0, ctx=ctx, workload=pname,
                                 tok_s=round(emitted/wall,3), wall_s=round(wall,4), emitted=emitted,
                                 rounds=emitted, accepted_drafts=0, acceptance_pct=0.0, tau=1.0,
                                 draft_ms=0.0, verify_ms=0.0, mtp_update_ms=0.0, rollback_ms=0.0,
                                 rollback_rounds=0, wall_ms_per_round=round(wall/emitted*1000,4),
                                 gpu_ms_per_emit=round(t_gpu/emitted*1000,4))
                    else:
                        sess.prefill(ids, chunk_size=256, sync=True)
                        # warmup
                        got=0
                        while got<warm:
                            em, _=sess.step(); got+=len(em)
                        stats0=len(sess.stats)
                        emitted_actual=0; t_wall=time.perf_counter(); out_toks=[]
                        while len(out_toks)<n:
                            em, _=sess.step(); out_toks.extend(em); emitted_actual+=len(em)
                        wall=time.perf_counter()-t_wall
                        sts=sess.stats[stats0:]
                        rounds=len(sts); acc=sum(s['accepted_drafts'] for s in sts)
                        roll=sum(1 for s in sts if s['rollback'])
                        rec=dict(kind='step2_bench129', ckpt=name, K=K, ctx=ctx, workload=pname,
                                 tok_s=round(n/wall,3), wall_s=round(wall,4),
                                 tok_s_emitted=round(emitted_actual/wall,3),
                                 emitted_target=n, emitted=emitted_actual, rounds=rounds, accepted_drafts=acc,
                                 acceptance_pct=round(100.0*acc/max(1,rounds*K),3),
                                 tau=round(emitted_actual/max(1,rounds),4),
                                 draft_ms=round(sum(s['draft_ms'] for s in sts)/rounds,4),
                                 verify_ms=round(sum(s['verify_ms'] for s in sts)/rounds,4),
                                 mtp_update_ms=round(sum(s['mtp_update_ms'] for s in sts)/rounds,4),
                                 rollback_ms=round(sum(s['rollback_us'] for s in sts)/rounds/1000.0,4),
                                 rollback_rounds=roll,
                                 wall_ms_per_round=round(wall/rounds*1000,4))
                    rec['vs_mia_ratio']=round(rec['tok_s']/(91.1 if ctx<=128 else 91.6),4)
                    rec['target_tokens']=n if K>0 else emitted
                    print(json.dumps(rec, sort_keys=True), flush=True)
                    with open(out,'a') as f: f.write(json.dumps(rec, sort_keys=True)+'\n')
            del sess, mtp; gc.collect(); torch.cuda.empty_cache()
        del eng; gc.collect(); torch.cuda.empty_cache()

if __name__=='__main__': main()
