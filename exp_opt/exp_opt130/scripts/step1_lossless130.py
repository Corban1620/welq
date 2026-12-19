"""exp130 Step 1: greedy T=0 regression (384/384 for K=1/2/3 on v127 & v128) +
Monte Carlo N=2000 lossless speculative-sampling distribution test (T=0.6 top_p=0.95)."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt130/scripts')]
import torch
from common130 import V127, V128, MTP, RES, cmp_logits
from welq.engine.qwen4_engine import Qwen4Engine, PrefixStateCache, resolve_model_dir
from welq.engine.qwen4_mtp import Qwen4MTP
from welq.engine.qwen4_spec import Qwen4SpecSession
from welq.engine.spec_sampling import (filter_probs_logits, direct_sample_many,
                                       rejection_sample_many)
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step1_lossless130.jsonl'
PROMPTS = {
    'coding_python_rust': "Write a Python function that returns the longest increasing subsequence of an integer list, then write the equivalent Rust implementation using binary search. Include concise comments.",
    'json_tool_call': "You are an API assistant. Generate a JSON array of twelve tool calls named get_weather for cities Paris, London, Tokyo and Rome, with fields city and units. Output only JSON.",
    'general_qa': "Explain in clear detail why the Roman Republic transformed into the Roman Empire, discussing the roles of Marius, Sulla, Pompey, Caesar and Augustus.",
}
FIXED_PROMPT = ("You are an expert Python engineer. Write a concise function that merges two sorted "
                "integer lists into one sorted list without using itertools. Include input checks "
                "and two example calls in your answer.")


@torch.no_grad()
def run_mc(eng, mtp, sess, ids_prefix, out, ckpt):
    temperature = 0.6; top_p = 0.95; top_k = 0; N = 2000
    pending0 = int(sess.prefill(ids_prefix, chunk_size=256, sync=True))
    # MTP draft distribution q for the token following pending0
    mtp.stack.copy_(eng.h.reshape(8192))
    mtp.tok_id.fill_(pending0)
    mtp.draft_chain(1, sync=True)
    q_probs = filter_probs_logits(mtp.logits, temperature=temperature, top_p=top_p, top_k=top_k)
    # K=0 direct target distribution p after processing pending0
    eng.run_token(pending0, use_graph=True, sync=True)
    p_probs = filter_probs_logits(eng.logits, temperature=temperature, top_p=top_p, top_k=top_k)
    gen_d = torch.Generator(device=eng.device).manual_seed(130)
    gen_r = torch.Generator(device=eng.device).manual_seed(131)
    direct = direct_sample_many(p_probs, N, generator=gen_d)
    rej = rejection_sample_many(p_probs, q_probs, N, generator=gen_r)
    V = int(p_probs.numel())
    hd = torch.bincount(direct, minlength=V).float() / N
    hr = torch.bincount(rej, minlength=V).float() / N
    tv = float(0.5 * (hd - hr).abs().sum().item())
    topv, topi = torch.topk(p_probs, 5)
    err = (hd[topi] - hr[topi]).abs()
    top5_max = float(err.max().item())
    top5_mean = float(err.mean().item())
    # exact p probabilities of top5 for reference
    exact_err = (hd[topi] - topv).abs().max().item()
    rec = dict(kind='step1_sampling130', ckpt=ckpt, N=N, temperature=temperature,
               top_p=top_p, top_k=top_k, prompt_tokens=len(ids_prefix),
               pending_token=int(pending0), tv=round(tv, 6),
               top5_prob_err_max=round(top5_max, 6), top5_prob_err_mean=round(top5_mean, 6),
               top5_direct_vs_exact_max=round(float(exact_err), 6),
               top5_tokens=[int(x) for x in topi.tolist()],
               top5_p=[round(float(x), 6) for x in topv.tolist()],
               top5_direct=[round(float(x), 6) for x in hd[topi].tolist()],
               top5_rej=[round(float(x), 6) for x in hr[topi].tolist()],
               pass_tv=bool(tv <= 0.03), pass_top5=bool(top5_max <= 0.015),
               pass_all=bool(tv <= 0.03 and top5_max <= 0.015))
    print(json.dumps(rec, sort_keys=True), flush=True)
    with open(out, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')
    return rec


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--tokens', type=int, default=128)
    ap.add_argument('--ckpts', default='v127,v128')
    args = ap.parse_args()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    prompts = {k: [int(x) for x in tok.encode(v, add_special_tokens=False)] for k, v in PROMPTS.items()}
    fixed_ids = [int(x) for x in tok.encode(FIXED_PROMPT, add_special_tokens=False)]
    ckpts = {'v127': V127, 'v128': V128}
    for name in args.ckpts.split(','):
        ck = ckpts[name]
        t0 = time.time()
        eng = Qwen4Engine(str(ck), max_ctx=8192, kv_dtype='bf16', verbose=False, model_dir=str(md))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        print(f'[step1] {name} loaded {time.time()-t0:.1f}s', flush=True)
        refs = {}
        for pname, ids in prompts.items():
            eng.reset_state(); eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
            seq = []; cur = int(eng.get_argmax())
            for _ in range(args.tokens):
                seq.append(cur)
                eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize(); cur = int(eng.get_argmax())
            refs[pname] = seq
        mtp = Qwen4MTP(eng, MTP, max_ctx=8192, kv_mode=1, verbose=False)
        for K in (1, 2, 3):
            sess = Qwen4SpecSession(eng, mtp, K=K, verbose=False)
            total = 0; match = 0; per = {}
            for pname, ids in prompts.items():
                sess.prefill(ids, chunk_size=256, sync=True)
                s0 = len(sess.stats)
                gen, _ = sess.generate(args.tokens)
                stats = sess.stats[s0:]
                ref = refs[pname]
                m = sum(int(a == b) for a, b in zip(gen, ref))
                per[pname] = dict(tokens=len(gen), match=m, pass_exact=bool(m == len(ref)),
                                  rounds=len(stats), accepted=sum(s['accepted_drafts'] for s in stats),
                                  rollback_rounds=sum(1 for s in stats if s['rollback']))
                total += len(ref); match += m
            rec = dict(kind='step1_greedy130', ckpt=name, K=K, tokens_per_prompt=args.tokens,
                       total_tokens=total, match_tokens=match,
                       pass_384=bool(match == total and total == 384), per_prompt=per)
            print(json.dumps(rec, sort_keys=True), flush=True)
            with open(out, 'a') as f:
                f.write(json.dumps(rec, sort_keys=True) + '\n')
            if K == 1:
                run_mc(eng, mtp, sess, fixed_ids, out, name)
            del sess; gc.collect(); torch.cuda.empty_cache()
        del mtp, eng; gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
