"""exp145 Step 2: v127 lossless greedy 384/384 (fixed M=8 + adaptive) and
N=2000 T=1.0 top_p=0.95 Monte-Carlo lossless check."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['WELQ_VERIFY_EAGER'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt' / 'exp_opt147' / 'scripts'))
import common147 as _C
from common147 import RES, V127, PYDEPS, append, run_env
DSPINE_PACKED = _C.DSPINE_INT8
os.environ.update({k: str(v) for k, v in run_env().items() if k != 'PATH'})
import torch

PROMPTS = {
    'coding_python_rust': "Write a Python function that returns the longest increasing subsequence of an integer list, then write the equivalent Rust implementation using binary search. Include concise comments.",
    'json_tool_call': "You are an API assistant. Generate a JSON array of twelve tool calls named get_weather for cities Paris, London, Tokyo and Rome, with fields city and units. Output only JSON.",
    'general_qa': "Explain in clear detail why the Roman Republic transformed into the Roman Empire, discussing the roles of Marius, Sulla, Pompey, Caesar and Augustus.",
}
FIXED_PROMPT = "def add(a, b):\n    return a + b\n\nprint(add(2, 3))"
DSPARK_THRESH = 0.3


def load_tok():
    sys.path.insert(0, str(PYDEPS))
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    from welq.engine.qwen4_engine import resolve_model_dir
    md = resolve_model_dir(None)
    return load_qwen4_tokenizer(md), md


@torch.no_grad()
def greedy_ref(eng, ids, n):
    eng.reset_state(); eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
    for _a in ('_w_scratch', '_w_scratch_lo'):
        if hasattr(eng, _a):
            delattr(eng, _a)
    torch.cuda.empty_cache()
    cur = int(eng.get_argmax()); out = []
    for _ in range(n):
        out.append(cur)
        eng.pre_step(cur); torch.cuda.synchronize(); eng.graph.replay(); torch.cuda.synchronize()
        cur = int(eng.get_argmax())
    return out


@torch.no_grad()
def run_greedy_mode(sess, ids, n):
    gc.collect(); torch.cuda.empty_cache()
    sess.prefill(ids, chunk_size=256, sync=True)
    s0 = len(sess.stats); out = []
    while len(out) < n:
        em, _ = sess.step()
        out.extend(em)
    torch.cuda.empty_cache()
    return out[:n], sess.stats[s0:]


@torch.no_grad()
def make_session(eng, thresh):
    from welq.engine.qwen4_dspine2 import Qwen4DSpine2DraftModel
    from welq.engine.qwen4_dspine2_spec import Qwen4DSpine2Session
    draft = Qwen4DSpine2DraftModel.from_int8(DSPINE_PACKED, target_engine=None, device=eng.device)
    sess = Qwen4DSpine2Session(eng, draft, spec_mode='dspine2', dspark_thresh=thresh, verbose=False)
    return sess


@torch.no_grad()
def run_mc(eng, fixed_ids):
    from welq.engine.spec_sampling import filter_probs_logits
    from welq.engine.qwen4_dspine2 import Qwen4DSpine2DraftModel
    from welq.engine.qwen4_dspine2_spec import Qwen4DSpine2Session
    # Target-only phase: prefill + one target forward of pending to get exact filtered p.
    # Do this BEFORE loading the draft so the 16 GB budget is comfortable.
    eng.capture_dspine_state = True
    eng.capture_dflash_taps = True
    eng.reset_state()
    pend0 = int(eng.prefill_chunked(fixed_ids, chunk_size=256, resume=False) is not None)
    torch.cuda.synchronize()
    pending = int(eng.get_argmax())
    eng.pre_step(pending); torch.cuda.synchronize(); eng._forward_ops(); torch.cuda.synchronize()
    p_logits = eng.logits.detach().float().clone()
    p_probs = filter_probs_logits(p_logits, 1.0, 0.95, 0).reshape(-1)
    eng.reset_state(); gc.collect(); torch.cuda.empty_cache()
    # Draft session: single prefill only (no second prefill with bound packed weights).
    draft = Qwen4DSpine2DraftModel.from_int8(DSPINE_PACKED, target_engine=None, device=eng.device)
    sess = Qwen4DSpine2Session(eng, draft, spec_mode='dspine2', dspark_thresh=None, verbose=False)
    pending2 = int(sess.prefill_cached(fixed_ids, chunk_size=256, sync=True, sample=False))
    assert pending2 == pending, (pending2, pending)
    pos = int(eng.pos.item())
    gen = torch.Generator(device=eng.device); gen.manual_seed(1450001)
    toks, confs, cids, cprobs = sess._draft_call(
        sess.adapter.prepare_draft_inputs(pending, pos), sampled=True,
        temperature=1.0, top_p=0.95, top_k=0, generator=gen)
    dev = eng.device
    q_ids = cids[0].long().clone(); q_probs = cprobs[0].float().clone()
    q_probs = q_probs / q_probs.sum().clamp_min(1e-20)
    N = 2000
    torch.manual_seed(145123)
    gen2 = torch.Generator(device=dev); gen2.manual_seed(1450001)
    cdf = torch.cumsum(q_probs, dim=0)
    u = torch.rand(N, device=dev, generator=gen2)
    di = torch.searchsorted(cdf.contiguous(), u.contiguous(), right=True).clamp_max(q_ids.numel() - 1)
    drafted = q_ids[di]
    p_d = p_probs[drafted]
    q_d = q_probs[di].clamp_min(1e-20)
    ratio = torch.clamp(p_d / q_d, max=1.0)
    acc = torch.rand(N, device=dev, generator=gen2) < ratio
    hist = torch.zeros_like(p_probs)
    hist.scatter_add_(0, drafted[acc], torch.ones(int(acc.sum()), device=dev))
    nrej = int((~acc).sum())
    res = p_probs.clone()
    res.scatter_add_(0, q_ids, -q_probs)
    res.clamp_min_(0.0)
    rs = float(res.sum())
    fb = int(rs <= 0.0)
    if nrej > 0 and rs > 0:
        res = res / rs
        bonus = torch.multinomial(res.reshape(1, -1), nrej, replacement=True, generator=gen2).reshape(-1)
        hist.scatter_add_(0, bonus, torch.ones(nrej, device=dev))
    h = hist / float(N)
    pv = float(p_probs.sum())
    pn = p_probs / pv
    tv = 0.5 * float((h - pn).abs().sum())
    topv, topi = torch.topk(pn, 5)
    top5_err = float((h[topi] - topv).abs().max())
    # Smoke the real sampled session path on the same fresh prefill state (draft call above
    # only read target caches; target state is untouched).
    em, smoke_rec = sess.step_sampled(temperature=1.0, top_p=0.95, top_k=0, generator=gen)
    rec = dict(kind='lossless_mc147', N=N, temperature=1.0, top_p=0.95,
               prompt_tokens=len(fixed_ids), pending_token=int(pending),
               support_q=int((q_probs > 0).sum()), support_p=int((p_probs > 0).sum()),
               tv=round(tv, 6), top5_prob_err_max=round(top5_err, 6),
               fallbacks=fb, accept_rate=round(float(acc.float().mean()), 6),
               top5_tokens=[int(x) for x in topi.tolist()],
               top5_p=[round(float(x), 6) for x in topv.tolist()],
               top5_hist=[round(float(x), 6) for x in h[topi].tolist()],
               smoke_step_sampled_emitted=len(em), smoke_fallback=bool(smoke_rec.get('fallback', False)),
               pass_tv=bool(tv <= 0.03), pass_top5=bool(top5_err <= 0.015),
               pass_all=bool(tv <= 0.03 and top5_err <= 0.015 and fb == 0 and not smoke_rec.get('fallback', False)))
    del sess, draft
    gc.collect(); torch.cuda.empty_cache()
    return rec

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='greedy,mc')
    ap.add_argument('--tokens', type=int, default=128)
    args = ap.parse_args()
    out = RES / 'step1_lossless147.jsonl'
    if out.exists() and args.mode == 'greedy,mc':
        out.unlink()
    tok, md = load_tok()
    prompts = {k: [int(x) for x in tok.encode(v, add_special_tokens=False)] for k, v in PROMPTS.items()}
    fixed_ids = [int(x) for x in tok.encode(FIXED_PROMPT, add_special_tokens=False)]
    from welq.engine.qwen4_engine import Qwen4Engine
    eng = Qwen4Engine(str(V127), max_ctx=2048, kv_dtype='bf16', verbose=False, model_dir=str(md))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    print('[lossless147] loaded vram', round(torch.cuda.memory_allocated() / 2**30, 2), flush=True)
    if 'greedy' in args.mode:
        # Target reference uses the same prefill path the spec session runs: DSpine2 sessions
        # set capture_dspine_state/capture_dflash_taps before target prefill, which routes
        # short prompts through the chunked prefill path instead of the decode-fast path.
        eng.capture_dspine_state = True
        eng.capture_dflash_taps = True
        refs = {pn: greedy_ref(eng, ids, args.tokens) for pn, ids in prompts.items()}
        print('[lossless147] refs done alloc', round(torch.cuda.memory_allocated()/2**30,3), 'free', round(torch.cuda.mem_get_info()[0]/2**30,3), flush=True)
        # free K=0 CUDA graph buffers before loading draft/verify graphs
        eng.reset_state(); gc.collect(); torch.cuda.empty_cache()
        for label, thresh in (('dspine2_fixed_m8', None), ('dspine2_adaptive', DSPARK_THRESH)):
            total = 0; match = 0; per = {}; all_stats = []
            for pn, ids in prompts.items():
                gc.collect(); torch.cuda.empty_cache()
                sess = make_session(eng, thresh)
                print('[lossless147] session',label,pn,'alloc',round(torch.cuda.memory_allocated()/2**30,3),'free',round(torch.cuda.mem_get_info()[0]/2**30,3),flush=True)
                out_toks, sts = run_greedy_mode(sess, ids, args.tokens)
                print('[lossless147] done prompt',pn,'alloc',round(torch.cuda.memory_allocated()/2**30,3),'free',round(torch.cuda.mem_get_info()[0]/2**30,3),flush=True)
                del sess; gc.collect(); torch.cuda.empty_cache()
                ref = refs[pn]
                m = sum(int(a == b) for a, b in zip(out_toks, ref))
                per[pn] = dict(tokens=len(out_toks), match=m, pass_exact=bool(m == len(ref)),
                               rounds=len(sts),
                               accepted=sum(int(s['accepted_drafts']) for s in sts),
                               rollbacks=sum(1 for s in sts if s.get('rollback')),
                               mean_M=round(sum(int(s['M']) for s in sts) / max(1, len(sts)), 3),
                               mean_tau=round(sum(int(s['emitted']) for s in sts) / max(1, len(sts)), 4))
                total += len(ref); match += m; all_stats += sts
            rec = dict(kind='lossless_greedy147', ckpt='v127', mode=label,
                       dspark_thresh=thresh, tokens_per_prompt=args.tokens, total_tokens=total,
                       match_tokens=match, pass_384=bool(match == total and total == 384),
                       mean_tau=round(sum(s['emitted'] for s in all_stats) / max(1, len(all_stats)), 4),
                       mean_draft_ms=round(sum(s['draft_ms'] for s in all_stats) / max(1, len(all_stats)), 3),
                       mean_verify_ms=round(sum(s['verify_ms'] for s in all_stats) / max(1, len(all_stats)), 3),
                       per_prompt=per)
            append(out, rec); assert rec['pass_384'], rec
    if 'mc' in args.mode:
        # fresh engine state for MC
        eng.reset_state()
        rec = run_mc(eng, fixed_ids)
        append(out, rec); assert rec['pass_all'], rec
    print('LOSSLESS147 DONE', flush=True)


if __name__ == '__main__':
    main()
