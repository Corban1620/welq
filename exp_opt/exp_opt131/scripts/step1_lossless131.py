"""exp131 Step 1: greedy 384/384 (K=1/2/3, v127/v128) + Monte Carlo N=2000
lossless checks for the fused native HIP sampler (q4_samp_stage1/2) and the
fused Leviathan-Chen acceptance+residual kernel (q4_spec_accept_bonus)."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt131/scripts')]
import torch
from common131 import V127, V128, MTP, RES
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_mtp import Qwen4MTP
from welq.engine.qwen4_spec import Qwen4SpecSession
from welq.engine.native_sampling import NativeSampler
from welq.engine.spec_sampling import (filter_probs_logits, direct_sample_many,
                                       spec_accept_and_sample_fast)
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step1_lossless131.jsonl'
PROMPTS = {
    'coding_python_rust': "Write a Python function that returns the longest increasing subsequence of an integer list, then write the equivalent Rust implementation using binary search. Include concise comments.",
    'json_tool_call': "You are an API assistant. Generate a JSON array of twelve tool calls named get_weather for cities Paris, London, Tokyo and Rome, with fields city and units. Output only JSON.",
    'general_qa': "Explain in clear detail why the Roman Republic transformed into the Roman Empire, discussing the roles of Marius, Sulla, Pompey, Caesar and Augustus.",
}
FIXED_PROMPT = ("You are an expert Python engineer. Write a concise function that merges two sorted "
                "integer lists into one sorted list without using itertools. Include input checks "
                "and two example calls in your answer.")


def append(out, rec):
    print(json.dumps(rec, sort_keys=True), flush=True)
    with open(out, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


@torch.no_grad()
def run_mc(eng, mtp, sess, ids_prefix, out, ckpt):
    temperature = 0.6; top_p = 0.95; top_k = 0; N = 2000
    pending0 = int(sess.prefill(ids_prefix, chunk_size=256, sync=True))
    mtp.stack.copy_(eng.h.reshape(8192))
    mtp.tok_id.fill_(pending0)
    mtp.draft_chain(1, sync=True)
    q_logits = mtp.logits.clone().detach().float()
    eng.run_token(pending0, use_graph=True, sync=True)
    p_logits = eng.logits.clone().detach().float()
    p_probs = filter_probs_logits(p_logits, temperature, top_p, top_k)
    q_probs = filter_probs_logits(q_logits, temperature, top_p, top_k)
    sampler = sess.sampler
    assert sampler is not None
    # descriptor parity on the real target/draft rows (multi-block stage1/2)
    logits_m = torch.stack([p_logits, p_logits], 0).contiguous()
    q_row = q_logits.reshape(1, -1).contiguous()
    sampler.filter_rows_async(logits_m, temperature, top_p, top_k)
    p_st = sampler.p_status[:2].tolist()
    p_cnt = int(sampler.p_count[0].item())
    p_ids = sampler.p_supp_ids[0, :p_cnt].cpu().tolist()
    p_w = sampler.p_supp_w[0, :p_cnt].float() / float(sampler.p_mass[0].item())
    ref_ids = (p_probs > 0).nonzero().flatten().cpu().tolist()
    ref_w = p_probs[ref_ids].cpu().tolist()
    supp_match = bool(set(p_ids) == set(ref_ids))
    order = sorted(range(len(ref_ids)), key=lambda i: ref_ids[i])
    w_err = max(abs(float(p_w[p_ids.index(t)]) - float(ref_w[i])) for i, t in enumerate(ref_ids))
    assert all(s == 0 for s in p_st) and supp_match and w_err < 1e-5, (p_st, supp_match, w_err)
    # 1) direct native sample_row distribution
    hist = torch.zeros_like(p_probs)
    t0 = time.perf_counter()
    fb_direct = 0
    for i in range(N):
        tok = sampler.sample_row(p_logits, temperature=temperature, top_p=top_p,
                                 top_k=top_k, seed=900000 + i)
        if tok is None:
            fb_direct += 1
            continue
        hist[tok] += 1
    t_direct = time.perf_counter() - t0
    hd = hist / float(N)
    tv_d = 0.5 * float((hd - p_probs).abs().sum())
    topv, topi = torch.topk(p_probs, 5)
    top5_d = float((hd[topi] - topv).abs().max())
    rec_d = dict(kind='step1_sampling131', ckpt=ckpt, path='direct_native', N=N,
                 temperature=temperature, top_p=top_p, top_k=top_k,
                 prompt_tokens=len(ids_prefix), pending_token=int(pending0),
                 support_p=int(ref_ids.__len__()), support_q=int((q_probs > 0).sum()),
                 descriptor_support_match=supp_match, descriptor_prob_err_max=w_err,
                 tv=round(tv_d, 6), top5_prob_err_max=round(top5_d, 6),
                 top5_prob_err_mean=round(float((hd[topi] - topv).abs().mean()), 6),
                 top5_tokens=[int(x) for x in topi.tolist()],
                 top5_p=[round(float(x), 6) for x in topv.tolist()],
                 top5_hist=[round(float(x), 6) for x in hd[topi].tolist()],
                 fallbacks=fb_direct, wall_s=round(t_direct, 3),
                 pass_tv=bool(tv_d <= 0.03), pass_top5=bool(top5_d <= 0.015),
                 pass_all=bool(tv_d <= 0.03 and top5_d <= 0.015 and fb_direct == 0))
    append(out, rec_d)
    # 2) fused native K=1 speculative path: sample draft from q, filter target p rows,
    #    fused accept + residual/bonus and emit accepted draft or residual token.
    draft_buf = torch.zeros(1, dtype=torch.int32, device=eng.device)
    hist2 = torch.zeros_like(p_probs)
    accs = 0; fb_fused = 0
    t0 = time.perf_counter()
    for i in range(N):
        sampler.sample_row_into(q_logits, draft_buf, desc_idx=0, temperature=temperature,
                                top_p=top_p, top_k=top_k, seed=1200000 + i)
        sampler.filter_rows_async(logits_m, temperature=temperature, top_p=top_p, top_k=top_k)
        res = sampler.accept_bonus(logits_m, q_row, draft_buf, 1,
                                   temperature=temperature, seed=1300000 + i)
        if res is None:
            fb_fused += 1
            continue
        r, bonus = res
        x = int(draft_buf.item())
        if x < 0:
            fb_fused += 1
            continue
        z = x if r == 1 else bonus
        hist2[z] += 1
        accs += int(r == 1)
    t_fused = time.perf_counter() - t0
    h2 = hist2 / float(N)
    tv_f = 0.5 * float((h2 - p_probs).abs().sum())
    top5_f = float((h2[topi] - topv).abs().max())
    expected_acc = float(torch.minimum(p_probs, q_probs).sum())
    rec_f = dict(kind='step1_sampling131', ckpt=ckpt, path='fused_spec_k1_native', N=N,
                 temperature=temperature, top_p=top_p, top_k=top_k,
                 prompt_tokens=len(ids_prefix), pending_token=int(pending0),
                 support_p=int(ref_ids.__len__()), support_q=int((q_probs > 0).sum()),
                 descriptor_support_match=supp_match, descriptor_prob_err_max=w_err,
                 tv=round(tv_f, 6), top5_prob_err_max=round(top5_f, 6),
                 top5_prob_err_mean=round(float((h2[topi] - topv).abs().mean()), 6),
                 top5_tokens=[int(x) for x in topi.tolist()],
                 top5_p=[round(float(x), 6) for x in topv.tolist()],
                 top5_hist=[round(float(x), 6) for x in h2[topi].tolist()],
                 accept_rate=round(accs / float(N), 6),
                 expected_accept_mass=round(expected_acc, 6),
                 fallbacks=fb_fused, wall_s=round(t_fused, 3),
                 pass_tv=bool(tv_f <= 0.03), pass_top5=bool(top5_f <= 0.015),
                 pass_all=bool(tv_f <= 0.03 and top5_f <= 0.015 and fb_fused == 0))
    append(out, rec_f)
    # 3) microbenchmark: native vs PyTorch reference filter/accept
    ev0 = torch.cuda.Event(enable_timing=True); ev1 = torch.cuda.Event(enable_timing=True)
    for _ in range(5):
        sampler.filter_rows_async(logits_m, temperature, top_p, top_k)
        sampler.accept_bonus(logits_m, q_row, draft_buf, 1, temperature=temperature, seed=42)
    torch.cuda.synchronize()
    ev0.record()
    for i in range(200):
        sampler.filter_rows_async(logits_m, temperature, top_p, top_k)
    ev1.record(); torch.cuda.synchronize()
    native_filter_ms = ev0.elapsed_time(ev1) / 200.0
    ev0.record()
    for i in range(200):
        sampler.accept_bonus(logits_m, q_row, draft_buf, 1, temperature=temperature, seed=5000 + i)
    ev1.record(); torch.cuda.synchronize()
    native_acc_ms = ev0.elapsed_time(ev1) / 200.0
    for _ in range(3):
        _p = filter_probs_logits(logits_m[:3], temperature, top_p, top_k)
        _q = filter_probs_logits(q_logits, temperature, top_p, top_k)
        _g = torch.Generator(device=eng.device).manual_seed(1)
        spec_accept_and_sample_fast(logits_m, q_row, [int(p_ids[0])], temperature=temperature,
                                    top_p=top_p, top_k=top_k, generator=_g)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        p_ref = filter_probs_logits(logits_m[:3], temperature, top_p, top_k)
        q_ref = filter_probs_logits(q_logits, temperature, top_p, top_k)
    torch.cuda.synchronize()
    torch_filter_ms = (time.perf_counter() - t0) / 20.0 * 1000.0
    t0 = time.perf_counter()
    for i in range(20):
        gen = torch.Generator(device=eng.device).manual_seed(5000 + i)
        spec_accept_and_sample_fast(logits_m, q_row, [int(p_ids[0])], temperature=temperature, top_p=top_p, top_k=top_k,
                                    generator=gen)
    torch.cuda.synchronize()
    torch_acc_ms = (time.perf_counter() - t0) / 20.0 * 1000.0
    rec_b = dict(kind='step1_micro131', ckpt=ckpt,
                 native_filter_3rows_ms=round(native_filter_ms, 4),
                 native_accept_bonus_ms=round(native_acc_ms, 4),
                 torch_reference_filter_3rows_plus_q_ms=round(torch_filter_ms, 4),
                 torch_reference_accept_ms=round(torch_acc_ms, 4),
                 native_sample_row_gpu_ms=None, native_sample_row_wall_ms=None,
                 pass_all=True)
    # sample_row GPU and wall microbench
    row = p_logits
    for _ in range(5):
        sampler.sample_row(row, temperature=temperature, top_p=top_p, top_k=top_k, seed=1)
    torch.cuda.synchronize()
    ev0.record()
    for i in range(200):
        sampler.ext.sample_row(row, sampler.s_bm, sampler.s_bs, sampler.s_cv, sampler.s_ci,
                               sampler.tok_buf, sampler.q_maxz, sampler.q_mass, sampler.q_cutoff,
                               sampler.q_status, sampler.q_count, sampler.p_supp_ids,
                               sampler.p_supp_w, temperature, top_k, top_p, 7000 + i, 0)
    ev1.record(); torch.cuda.synchronize()
    rec_b['native_sample_row_gpu_ms'] = round(ev0.elapsed_time(ev1) / 200.0, 4)
    t0 = time.perf_counter()
    for i in range(500):
        sampler.sample_row(row, temperature=temperature, top_p=top_p, top_k=top_k,
                           seed=10000 + i)
    rec_b['native_sample_row_wall_ms'] = round((time.perf_counter() - t0) / 500.0 * 1000.0, 4)
    append(out, rec_b)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--tokens', type=int, default=128)
    ap.add_argument('--ckpts', default='v127,v128')
    ap.add_argument('--mode', default='greedy,mc')
    args = ap.parse_args()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    prompts = {k: [int(x) for x in tok.encode(v, add_special_tokens=False)] for k, v in PROMPTS.items()}
    fixed_ids = [int(x) for x in tok.encode(FIXED_PROMPT, add_special_tokens=False)]
    ckpts = {'v127': V127, 'v128': V128}
    modes = args.mode.split(',')
    for name in args.ckpts.split(','):
        ck = ckpts[name]
        t0 = time.time()
        eng = Qwen4Engine(str(ck), max_ctx=8192, kv_dtype='bf16', verbose=False, model_dir=str(md))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        print(f'[step1-131] {name} loaded {time.time()-t0:.1f}s', flush=True)
        mtp = Qwen4MTP(eng, MTP, max_ctx=8192, kv_mode=1, verbose=False)
        if 'greedy' in modes:
            refs = {}
            for pname, ids in prompts.items():
                eng.reset_state(); eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
                seq = []; cur = int(eng.get_argmax())
                for _ in range(args.tokens):
                    seq.append(cur)
                    eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize(); cur = int(eng.get_argmax())
                refs[pname] = seq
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
                rec = dict(kind='step1_greedy131', ckpt=name, K=K, tokens_per_prompt=args.tokens,
                           total_tokens=total, match_tokens=match,
                           pass_384=bool(match == total and total == 384), per_prompt=per)
                append(out, rec)
                if K == 1:
                    pass
                del sess; gc.collect(); torch.cuda.empty_cache()
        if 'mc' in modes:
            sess = Qwen4SpecSession(eng, mtp, K=1, verbose=False)
            run_mc(eng, mtp, sess, fixed_ids, out, name)
            del sess; gc.collect(); torch.cuda.empty_cache()
        del mtp, eng; gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
