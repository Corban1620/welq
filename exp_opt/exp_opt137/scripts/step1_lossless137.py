"""exp137 Step 1/2 lossless gate:
  * greedy T=0 384/384 exact match vs K=0 for DFlash-2 fixed M=8, DSpark-truncated and DMTP
    on BOTH v127 and v128;
  * sampled T=0.6 top_p=0.95 Monte-Carlo N=2000 TV <= 0.03 / top-5 max err <= 0.015 on
    both checkpoints (DFlash-2 fixed K=7 delta proposals + DMTP K=7 mixed q0/delta).
"""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt137/scripts')]
import torch
from common137 import RES, V127, V128, MTP, DF_DIR, append
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_dflash2 import Qwen4DFlash2
from welq.engine.qwen4_dflash_spec import Qwen4DFlashSession
from welq.engine.qwen4_mtp import Qwen4MTP
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step1_lossless137.jsonl'
CKPTS = {'v127': V127, 'v128': V128}
PROMPTS = {
    'coding_python_rust': "Write a Python function that returns the longest increasing subsequence of an integer list, then write the equivalent Rust implementation using binary search. Include concise comments.",
    'json_tool_call': "You are an API assistant. Generate a JSON array of twelve tool calls named get_weather for cities Paris, London, Tokyo and Rome, with fields city and units. Output only JSON.",
    'general_qa': "Explain in clear detail why the Roman Republic transformed into the Roman Empire, discussing the roles of Marius, Sulla, Pompey, Caesar and Augustus.",
}
FIXED_PROMPT = ("You are an expert Python engineer. Write a concise function that merges two sorted "
                "integer lists into one sorted list without using itertools. Include input checks "
                "and two example calls in your answer.")
DSPARK_THRESH = 0.3


@torch.no_grad()
def greedy_ref(eng, ids, n):
    eng.reset_state(); eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
    cur = int(eng.get_argmax()); out = []
    for _ in range(n):
        out.append(cur)
        eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
        cur = int(eng.get_argmax())
    return out


@torch.no_grad()
def run_greedy_mode(sess, ids, n):
    sess.prefill(ids, chunk_size=256, sync=True)
    s0 = len(sess.stats); out = []
    while len(out) < n:
        em, _ = sess.step(); out.extend(em)
    return out[:n], sess.stats[s0:]


@torch.no_grad()
def run_mc(eng, mtp, df, fixed_ids, ckpt):
    temperature = 0.6; top_p = 0.95; top_k = 0; N = 2000
    from welq.engine.native_sampling import NativeSampler
    from welq.engine.spec_sampling import filter_probs_logits
    # DMTP session prefill with h_stack gives synchronized MTP context + prompt taps.
    sess = Qwen4DFlashSession(eng, df, mtp=mtp, spec_mode='dmtp')
    pending = int(sess.prefill(fixed_ids, chunk_size=256, sync=True))
    pos = int(eng.pos.item())
    drafts, confs = df.draft(pending, pos, use_graph=True)
    mtp_first = sess._mtp_first_greedy(pending)
    q_logits = mtp.logits.detach().float().clone()
    # target distribution for the token after pending (one real target forward)
    eng.pre_step(pending); eng._forward_ops(); torch.cuda.synchronize()
    p_logits = eng.logits.detach().float().clone()
    sampler = sess.sampler
    assert sampler is not None
    p_probs = filter_probs_logits(p_logits, temperature, top_p, top_k)
    q_probs = filter_probs_logits(q_logits, temperature, top_p, top_k)
    # Build M=8 target rows repeated from the same real distribution so the kernel can
    # run the full 7-draft proposal path; token at position 1 distribution is p_logits.
    logits_m = p_logits.reshape(1, -1).expand(8, -1).contiguous()
    sampler.filter_rows_async(logits_m, temperature, top_p, top_k)
    p_st = sampler.p_status[:8].tolist()
    p_cnt = int(sampler.p_count[0].item())
    p_ids = sampler.p_supp_ids[0, :p_cnt].cpu().tolist()
    p_w = sampler.p_supp_w[0, :p_cnt].float() / float(sampler.p_mass[0].item())
    ref_ids = (p_probs > 0).nonzero().flatten().cpu().tolist()
    supp_match = bool(set(p_ids) == set(ref_ids))
    # descriptor support error
    p_ref_w = {int(t): float(p_probs[t].item()) for t in ref_ids}
    w_err = max(abs(float(p_w[i]) - p_ref_w[int(t)]) for i, t in enumerate(p_ids))
    topv, topi = torch.topk(p_probs, 5)
    assert all(s == 0 for s in p_st) and supp_match and w_err < 1e-5, (p_st, supp_match, w_err)
    dev = eng.device
    base_rec = dict(ckpt=ckpt, N=N, temperature=temperature, top_p=top_p, top_k=top_k,
                    prompt_tokens=len(fixed_ids), pending_token=int(pending),
                    mtp_first=mtp_first, dflash_drafts=list(map(int, drafts)),
                    support_p=len(ref_ids), support_q=int((q_probs > 0).sum()),
                    descriptor_support_match=supp_match, descriptor_prob_err_max=round(w_err, 9),
                    top5_tokens=[int(x) for x in topi.tolist()],
                    top5_p=[round(float(x), 6) for x in topv.tolist()])
    # ---- DFlash-2 fixed M=8: q = delta at each draft token; collect token at position 1 ----
    draft_t = torch.tensor(list(drafts), dtype=torch.int32, device=dev)
    hist = torch.zeros_like(p_probs)
    fb = 0; acc = 0
    for i in range(N):
        res = sampler.accept_bonus_mixed(logits_m, logits_m, draft_t, 7, n_q=0,
                                         temperature=temperature, seed=3400000 + i)
        if res is None:
            fb += 1; continue
        r, bonus = res
        z = int(drafts[0]) if r >= 1 else int(bonus)
        hist[z] += 1; acc += int(r >= 1)
    h = hist / float(N)
    tv = 0.5 * float((h - p_probs).abs().sum())
    top5_err = float((h[topi] - topv).abs().max())
    rec = dict(kind='lossless_mc137', mode='dflash2_fixed_k7', **base_rec,
               tv=round(tv, 6), top5_prob_err_max=round(top5_err, 6),
               top5_prob_err_mean=round(float((h[topi] - topv).abs().mean()), 6),
               top5_hist=[round(float(x), 6) for x in h[topi].tolist()],
               accept_rate=round(acc / N, 6),
               expected_accept_mass=round(float(p_probs[int(drafts[0])].item()), 6),
               fallbacks=fb, pass_tv=bool(tv <= 0.03), pass_top5=bool(top5_err <= 0.015),
               pass_all=bool(tv <= 0.03 and top5_err <= 0.015 and fb == 0))
    append(OUT, rec); assert rec['pass_all'], rec
    # ---- DMTP: T1 sampled from filtered MTP q, then DFlash continuation delta tokens ----
    draft_buf = torch.zeros(1, dtype=torch.int32, device=dev)
    dmtp_drafts = torch.tensor(list(drafts), dtype=torch.int32, device=dev)
    hist2 = torch.zeros_like(p_probs); fb2 = 0; acc2 = 0
    q_row = q_logits.reshape(1, -1).contiguous()
    for i in range(N):
        sampler.sample_row_into(q_logits, draft_buf, desc_idx=0, temperature=temperature,
                                top_p=top_p, top_k=top_k, seed=3500000 + i)
        x = int(draft_buf.item())
        if x < 0:
            fb2 += 1; continue
        # full K=7 mixed proposal: position0 uses q (MTP), rest deterministic DFlash continuity
        dmtp_drafts[0] = x
        res = sampler.accept_bonus_mixed(logits_m, q_row, dmtp_drafts, 7, n_q=1,
                                         temperature=temperature, seed=3600000 + i)
        if res is None:
            fb2 += 1; continue
        r, bonus = res
        z = x if r >= 1 else int(bonus)
        hist2[z] += 1; acc2 += int(r >= 1)
    h2 = hist2 / float(N)
    tv2 = 0.5 * float((h2 - p_probs).abs().sum())
    top5_err2 = float((h2[topi] - topv).abs().max())
    expected_acc = float(torch.minimum(p_probs, q_probs).sum())
    rec2 = dict(kind='lossless_mc137', mode='dmtp_k7', **base_rec,
                tv=round(tv2, 6), top5_prob_err_max=round(top5_err2, 6),
                top5_prob_err_mean=round(float((h2[topi] - topv).abs().mean()), 6),
                top5_hist=[round(float(x), 6) for x in h2[topi].tolist()],
                accept_rate=round(acc2 / N, 6), expected_accept_mass=round(expected_acc, 6),
                fallbacks=fb2, pass_tv=bool(tv2 <= 0.03), pass_top5=bool(top5_err2 <= 0.015),
                pass_all=bool(tv2 <= 0.03 and top5_err2 <= 0.015 and fb2 == 0))
    append(OUT, rec2); assert rec2['pass_all'], rec2
    del sess
    gc.collect(); torch.cuda.empty_cache()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpts', default='v127,v128')
    ap.add_argument('--mode', default='greedy,mc'); ap.add_argument('--tokens', type=int, default=128)
    args = ap.parse_args()
    if OUT.exists() and args.mode == 'greedy,mc':
        OUT.unlink()
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    prompts = {k: [int(x) for x in tok.encode(v, add_special_tokens=False)] for k, v in PROMPTS.items()}
    fixed_ids = [int(x) for x in tok.encode(FIXED_PROMPT, add_special_tokens=False)]
    for name in args.ckpts.split(','):
        eng = Qwen4Engine(str(CKPTS[name]), max_ctx=8192, kv_dtype='bf16', verbose=False,
                          model_dir=str(md), engram_offload='ram')
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        df = Qwen4DFlash2(eng, model_dir=DF_DIR, quant='bf16')
        mtp = Qwen4MTP(eng, MTP, max_ctx=8192, kv_mode=1, verbose=False)
        print('[lossless137] loaded', name, 'vram', round(torch.cuda.memory_allocated()/2**30, 2), flush=True)
        if 'greedy' in args.mode:
            refs = {}
            for pn, ids in prompts.items():
                refs[pn] = greedy_ref(eng, ids, args.tokens)
            for label, mode, thresh in (('dflash2_fixed_m8', 'dflash2', None),
                                        ('dflash2_dspark', 'dflash2', DSPARK_THRESH),
                                        ('dmtp_fixed_m8', 'dmtp', None)):
                sess = Qwen4DFlashSession(eng, df, mtp=(mtp if mode == 'dmtp' else None),
                                          spec_mode=mode,
                                          dspark_thresh=(thresh if mode == 'dflash2' else None))
                total = 0; match = 0; per = {}; all_stats = []
                for pn, ids in prompts.items():
                    out, sts = run_greedy_mode(sess, ids, args.tokens)
                    ref = refs[pn]
                    m = sum(int(a == b) for a, b in zip(out, ref))
                    per[pn] = dict(tokens=len(out), match=m, pass_exact=bool(m == len(ref)),
                                   rounds=len(sts),
                                   accepted=sum(int(s['accepted_drafts']) for s in sts),
                                   rollbacks=sum(1 for s in sts if s.get('rollback')))
                    total += len(ref); match += m; all_stats += sts
                rec = dict(kind='greedy_parity137', ckpt=name, mode=label,
                           dspark_thresh=(thresh if label == 'dflash2_dspark' else None),
                           tokens_per_prompt=args.tokens, total_tokens=total,
                           match_tokens=match, pass_384=bool(match == total and total == 384),
                           mean_tau=round(sum(s['emitted'] for s in all_stats)/len(all_stats), 4),
                           per_prompt=per)
                append(OUT, rec); assert rec['pass_384'], rec
                del sess; gc.collect(); torch.cuda.empty_cache()
        if 'mc' in args.mode:
            run_mc(eng, mtp, df, fixed_ids, name)
        del mtp, df, eng; gc.collect(); torch.cuda.empty_cache()
    print('LOSSLESS137 DONE', flush=True)


if __name__ == '__main__':
    main()
