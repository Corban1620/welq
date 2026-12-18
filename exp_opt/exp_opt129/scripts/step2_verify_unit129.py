"""exp129 Step 2 unit: small-M fused verify graph vs sequential B=1 on v128 (acceptance,
rejection+rollback, state parity, speed, rollback VRAM accounting)."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'), str(ROOT/'exp_opt/exp_opt129/scripts')]
import torch
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_verify import Qwen4Verify
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

V128=ROOT/'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'
OUT=ROOT/'exp_opt/exp_opt129/results/step2_verify_unit129.jsonl'

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--M',type=int,default=3)
    ap.add_argument('--kv-dtype',default='bf16'); ap.add_argument('--out',default=str(OUT))
    args=ap.parse_args(); M=args.M; K=M-1; out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    _ensure_tokenizer_deps(); md=resolve_model_dir(str(V128),None); tok=load_qwen4_tokenizer(md)
    prompt="Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer:"
    ids=[int(x) for x in tok.encode(prompt,add_special_tokens=False)]
    eng=Qwen4Engine(str(V128),max_ctx=8192,kv_dtype=args.kv_dtype,verbose=False,model_dir=str(md))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    ver=Qwen4Verify(eng,M,verbose=True)
    ver.capture_graph()
    eng.reset_state()
    # reference greedy sequence from K=0
    eng.prefill_chunked(ids,chunk_size=256)
    seq=[]; cur=int(eng.get_argmax())
    for _ in range(40):
        seq.append(cur); eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize(); cur=int(eng.get_argmax())
    # fresh state for verify full-accept batches
    eng.reset_state(); eng.prefill_chunked(ids,chunk_size=256)
    base=0; full_ok=True; full_detail=[]
    # consume 30 tokens in chunks: each verify emits 3 tokens (pending + 2 accepted) and carries bonus
    # use sequential queue: pending=seq[pos], drafts=seq[pos+1:pos+M]
    pos=0; emitted=[]; pending=seq[0]
    while pos+M <= 30:
        toks=[seq[pos+i] for i in range(M)]
        r=ver.verify(toks)
        ok=(r['accepted_drafts']==K and not r['rollback'] and r['bonus']==(seq[pos+M] if pos+M<len(seq) else r['bonus']))
        full_ok=full_ok and ok
        full_detail.append(dict(pos=pos,ok=ok,accepted=r['accepted_drafts'],bonus=r['bonus'],
                                expect=seq[pos+M] if pos+M<len(seq) else None,pre_us=r['pre_us']))
        emitted.extend(toks[:r['accepted_drafts']+1])
        pos+=r['accepted_drafts']+1
        # full accept advanced pos by M each call; loop increments pos variable via above
    # rejection tests from fresh state
    eng.reset_state(); eng.prefill_chunked(ids,chunk_size=256)
    bad=[seq[0], seq[1] if K>=1 else seq[0], (seq[2]+1)%248320 if K>=2 else 0]
    bad=bad[:M]
    r0=ver.verify(bad)
    # expected r=1 if seq[1] correct then draft2 wrong; for M=2 r=0 if bad[1] wrong
    exp_r=0
    for j in range(K):
        if bad[j+1]==seq[j+1]: exp_r+=1
        else: break
    c=exp_r+1
    # state after rollback should equal K=0 after processing bad[:c]; compare next greedy tokens
    nxt_rollback=int(eng.get_argmax()); pos_rb=int(eng.pos.item())
    # reference fresh state K=0 processing bad[:c]
    eng.reset_state(); eng.prefill_chunked(ids,chunk_size=256)
    for tkn in bad[:c]:
        eng.pre_step(tkn); eng.graph.replay(); torch.cuda.synchronize()
    ref_next=int(eng.get_argmax()); pos_ref=int(eng.pos.item())
    rb_ok=bool(r0['rollback']==(exp_r<K) and r0['accepted_drafts']==exp_r and nxt_rollback==ref_next and pos_rb==pos_ref)
    # timing: collect 32 full-accept verify steps (need fresh states repeat? just reuse engine state
    # advancing pos; prepare tokens from seq cyclic but accept may break; instead measure graph replay
    # with fixed tokens on a reset state up to context? Use fresh reset prefill each 8 steps expensive.)
    eng.reset_state(); eng.prefill_chunked(ids,chunk_size=256)
    # warmup 4 steps with seq tokens
    pos=0
    while pos+M<=16:
        ver.verify([seq[pos+i] for i in range(M)]); pos+=M
    # timed 16 full steps (pos advances; max ctx 8192 enough)
    times=[]; pre_times=[]; warm_ms=0.0
    nsteps=16; pos=0
    # restart fresh to get exact tokens? just feed seq repeating accepted? ensure full accept for timing:
    eng.reset_state(); eng.prefill_chunked(ids,chunk_size=256)
    st=torch.cuda.Event(enable_timing=True); en=torch.cuda.Event(enable_timing=True)
    total_rb=0.0
    for i in range(nsteps):
        toks=[seq[(pos+j)%len(seq)] for j in range(M)]
        # ensure drafts predict next? if sequence cyclic may fail and rollback; still measures work but
        # record actual. Better use fixed valid stream: generate via model? Use current argmax only K=0?
        r=ver.verify(toks)
        times.append(r['step_ms']); pre_times.append(r['pre_us']); total_rb+=r['rollback_us']
        pos+=r['accepted_drafts']+1 if r['accepted_drafts']<K else M
        if pos+M>len(seq): pos=0
        # restore state to fresh prefill every 4 steps would reset timing; skip for rough estimate
    rec=dict(kind='step2_verify_unit129', ckpt='v128', M=M, K=K, kv_dtype=args.kv_dtype,
             rollback_backup_bytes=int(ver.backup_bytes), backup_le_65mb=bool(ver.backup_bytes<=65*1024*1024),
             full_accept_all=bool(full_ok), full_accept_steps=len(full_detail),
             full_detail=full_detail[:8],
             rejection=dict(tokens=bad, result=r0, expected_r=exp_r, next_rollback=nxt_rollback,
                            next_ref=ref_next, pos_rollback=pos_rb, pos_ref=pos_ref, pass_rb=rb_ok),
             timing=dict(steps=nsteps, mean_ms=round(sum(times)/len(times),4),
                         mean_pre_us=round(sum(pre_times)/len(pre_times),3),
                         rollback_us=round(total_rb,2)),
             wall_s=None)
    print(json.dumps(rec, sort_keys=True), flush=True)
    with open(out,'a') as f: f.write(json.dumps(rec, sort_keys=True)+'\n')

if __name__=='__main__': main()
