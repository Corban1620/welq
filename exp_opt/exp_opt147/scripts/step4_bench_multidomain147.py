"""exp145 Step 4: v127-only temp=1.0/top_p=0.95 multi-domain benchmark
(K=0, MTP, DFlash-2, DSpine2 fixed M=8, DSpine2 adaptive). Run one --mode per process."""
from __future__ import annotations
import os, sys, json, time, argparse, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt' / 'exp_opt147' / 'scripts'))
import common147 as _C
from common147 import (RES, WORK, V127, SMOKE, CODE_EDIT_PROMPTS, load_tok, append, run_env)
DSPINE_PACKED = _C.DSPINE_INT8
os.environ.update({k: str(v) for k, v in run_env().items() if k != 'PATH'})
import torch
MTP_PATH = ROOT / 'exp_opt/exp_opt129/work/mtp_welq.pt'
DFLASH_DIR = ROOT / 'exp_opt/exp_opt137/work/dflash2'


def build_prompts(tok):
    items = json.load(open(SMOKE))['items']
    def smoke_cat(domain):
        return [dict(id=f'smoke_{i}', category=cat, ids=[int(x) for x in it['ids']][:int(it['tpos'][0])],
                     prompt_tokens=int(it['tpos'][0]))
                for i, it in enumerate(items) if it['domain'] == domain
                for cat in [('Code-Edit/Diff' if 'Editing' in domain or 'Agentic' in domain else
                             'Code Gen' if 'Generation' in domain else
                             'Tools/JSON' if domain.startswith('Tools') else
                             'Math/Reasoning' if domain == 'Mathematics' else 'General Chat')]]
    prompts = []
    # Code-Edit/Diff: 4 dedicated edit prompts
    for i, (pid, text) in enumerate(CODE_EDIT_PROMPTS):
        ids = [int(x) for x in tok.encode(text, add_special_tokens=False)]
        prompts.append(dict(id=f'edit_{pid}', category='Code-Edit/Diff', ids=ids, prompt_tokens=len(ids)))
    # Code Gen: 2 smoke + 2 custom
    prompts += smoke_cat('Code Generation')
    for i, text in enumerate([
        "Write a Python function that takes a directory tree and returns a nested dictionary with file sizes. Include error handling and a short usage example.",
        "Implement a C++ function that finds all strongly connected components of a directed graph using Tarjan's algorithm. Explain the key invariants in comments.",
    ]):
        ids = [int(x) for x in tok.encode(text, add_special_tokens=False)]
        prompts.append(dict(id=f'codegen_custom_{i}', category='Code Gen', ids=ids, prompt_tokens=len(ids)))
    # Tools/JSON: 4 smoke across tool domains
    tool_sm = [p for d in ('Tools (Parallel)', 'Tools (Single)', 'Tools (Multi-Step)', 'Tools (No-Call)')
               for p in smoke_cat(d)]
    prompts += tool_sm[:4]
    # Math/Reasoning: 2 smoke + 2 custom
    prompts += smoke_cat('Mathematics')
    for i, text in enumerate([
        "A train leaves at 8:15 and travels at 72 km/h for 2 hours 45 minutes. It then slows to 48 km/h for 90 minutes. Compute the total distance and explain each step.",
        "Find all integers n such that n^2 + 19n + 92 is a perfect square. Show a complete proof and verify each solution.",
    ]):
        ids = [int(x) for x in tok.encode(text, add_special_tokens=False)]
        prompts.append(dict(id=f'math_custom_{i}', category='Math/Reasoning', ids=ids, prompt_tokens=len(ids)))
    # General Chat: 4 smoke (2 general, 1 multi-turn, 1 short)
    gc_s = smoke_cat('General Chat')[:2] + smoke_cat('Multi-Turn Chat')[:1] + smoke_cat('Short Chat')[:1]
    prompts += gc_s
    for p in prompts:
        p.setdefault('prompt_tokens', len(p['ids']))
    return prompts


def _sample_logits(eng, generator):
    from welq.engine.spec_sampling import filter_probs_logits, sample_probs_from_probs
    p = filter_probs_logits(eng.logits, 1.0, 0.95, 0.0)
    return int(sample_probs_from_probs(p, generator=generator).item())


@torch.no_grad()
def run_k0(eng, prompts, ntok, out_path):
    gen = torch.Generator(device=eng.device); gen.manual_seed(145999)
    # warm decode
    eng.reset_state(); eng.prefill_chunked([10, 20, 30], chunk_size=64)
    cur = _sample_logits(eng, gen); eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
    eng.reset_state()
    for pi, pr in enumerate(prompts):
        g = torch.Generator(device=eng.device); g.manual_seed(1451000 + pi)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter(); eng.reset_state(); eng.prefill_chunked(pr['ids'], chunk_size=256)
        torch.cuda.synchronize(); prefill_s = time.perf_counter() - t0
        pending = _sample_logits(eng, g)
        out = [pending]; cur = pending
        t1 = time.perf_counter()
        while len(out) < ntok:
            eng.pre_step(cur); torch.cuda.synchronize(); eng.graph.replay(); torch.cuda.synchronize()
            cur = _sample_logits(eng, g)
            out.append(cur)
        decode_s = time.perf_counter() - t1
        rec = dict(kind='bench_md147', mode='k0', category=pr['category'], prompt_id=pr['id'],
                   prompt_tokens=pr['prompt_tokens'], requested_tokens=ntok, emitted_tokens=len(out),
                   temperature=1.0, top_p=0.95, top_k=0, prefill_s=round(prefill_s, 3),
                   decode_s=round(decode_s, 4), req_tok_s=round(ntok / max(decode_s, 1e-9), 3),
                   emit_tok_s=round(len(out) / max(decode_s, 1e-9), 3), tau=1.0,
                   draft_ms=0.0, verify_ms=0.0, rounds=len(out) - 1,
                   peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                   peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4),
                   output_ids=[int(x) for x in out])
        append(out_path, rec)


@torch.no_grad()
def _make_sess(eng, mode):
    if mode == 'mtp':
        from welq.engine.qwen4_mtp import Qwen4MTP
        from welq.engine.qwen4_spec import Qwen4SpecSession
        mtp = Qwen4MTP(eng, MTP_PATH, max_ctx=2048, kv_mode=3, verbose=False)
        sess = Qwen4SpecSession(eng, mtp, K=2, verbose=False, conf_thresh=0.94,
                                suffix_draft=False, kmax=5)
        sess.prewarm()
        return sess
    if mode == 'dflash2':
        from welq.engine.qwen4_dflash2 import Qwen4DFlash2
        from welq.engine.qwen4_dflash_spec import Qwen4DFlashSession
        df = Qwen4DFlash2(eng, model_dir=DFLASH_DIR, verbose=False, quant='bf16')
        sess = Qwen4DFlashSession(eng, df, spec_mode='dflash2', dspark_thresh=None, verbose=False)
        sess.prewarm(all_m=False)
        return sess
    from welq.engine.qwen4_dspine2 import Qwen4DSpine2DraftModel
    from welq.engine.qwen4_dspine2_spec import Qwen4DSpine2Session
    draft = Qwen4DSpine2DraftModel.from_int8(DSPINE_PACKED, target_engine=None, device=eng.device)
    thresh = None if mode in ('dspine2_fixed', 'dspine2_int8') else 0.3
    return Qwen4DSpine2Session(eng, draft, spec_mode='dspine2', dspark_thresh=thresh, verbose=False)


@torch.no_grad()
def run_spec(eng, prompts, ntok, mode, out_path):
    for pi, pr in enumerate(prompts):
        gc.collect(); torch.cuda.empty_cache()
        sess = _make_sess(eng, mode)
        g = torch.Generator(device=eng.device); g.manual_seed(1451000 + pi)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        eng.reset_state()
        pending = int(sess.prefill_cached(pr['ids'], chunk_size=256, sync=True, sample=True,
                                          temperature=1.0, top_p=0.95, top_k=0, generator=g))
        torch.cuda.synchronize(); prefill_s = time.perf_counter() - t0
        for _a in ('_w_scratch', '_w_scratch_lo'):
            if hasattr(eng, _a):
                delattr(eng, _a)
        torch.cuda.empty_cache()
        if mode.startswith('dspine2'):
            # capture draft graph outside the timed decode loop without mutating target state
            gw = torch.Generator(device=eng.device); gw.manual_seed(145888)
            pos = int(eng.pos.item())
            kw = sess.adapter.prepare_draft_inputs(pending, pos)
            sess._draft_call(kw, sampled=True, temperature=1.0, top_p=0.95, top_k=0, generator=gw)
            torch.cuda.synchronize()
        out = [pending]; skip = True; t1 = time.perf_counter(); st0 = len(sess.stats)
        while len(out) < ntok:
            em, _ = sess.step_sampled(temperature=1.0, top_p=0.95, top_k=0, generator=g)
            em = [int(x) for x in em]
            if skip:
                em = em[1:]; skip = False
            out.extend(em[:ntok - len(out)])
        decode_s = time.perf_counter() - t1
        sts = sess.stats[st0:]
        rounds = max(1, len(sts))
        raw_emit = sum(int(s.get('emitted', 0)) for s in sts)
        rec = dict(kind='bench_md147', mode=mode, category=pr['category'], prompt_id=pr['id'],
                   prompt_tokens=pr['prompt_tokens'], requested_tokens=ntok, emitted_tokens=len(out),
                   temperature=1.0, top_p=0.95, top_k=0, prefill_s=round(prefill_s, 3),
                   decode_s=round(decode_s, 4), req_tok_s=round(ntok / max(decode_s, 1e-9), 3),
                   emit_tok_s=round(len(out) / max(decode_s, 1e-9), 3),
                   tau=round(raw_emit / rounds, 4),
                   draft_ms=round(sum(float(s.get('draft_ms', 0.0)) for s in sts) / rounds, 4),
                   draft_prep_ms=round(sum(float(s.get('draft_prep_ms', 0.0)) for s in sts) / rounds, 4),
                   draft_call_ms=round(sum(float(s.get('draft_call_ms', 0.0)) for s in sts) / rounds, 4),
                   df_draft_ms=round(sum(float(s.get('df_draft_ms', 0.0)) for s in sts) / rounds, 4),
                   verify_ms=round(sum(float(s.get('verify_ms', 0.0)) for s in sts) / rounds, 4),
                   replay_ms=round(sum(float(s.get('replay_ms', 0.0)) for s in sts) / rounds, 4),
                   reject_ms=round(sum(float(s.get('reject_ms', 0.0)) for s in sts) / rounds, 4),
                   commit_ms=round(sum(float(s.get('commit_ms', 0.0)) for s in sts) / rounds, 4),
                   rounds=len(sts), mean_M=round(sum(float(s.get('M', 0)) for s in sts) / rounds, 3),
                   fallbacks=sum(1 for s in sts if s.get('fallback')),
                   peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                   peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4),
                   output_ids=[int(x) for x in out])
        append(out_path, rec)
        print(f"[bench147] {mode} {pr['category']}/{pr['id']} tau={rec['tau']} "
              f"tok/s={rec['req_tok_s']} draft={rec['draft_ms']}ms verify={rec['verify_ms']}ms "
              f"peak={rec['peak_alloc_gib']}/{rec['peak_reserved_gib']} GiB", flush=True)
        del sess; gc.collect(); torch.cuda.empty_cache()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True,
                    choices=['k0', 'mtp', 'dflash2', 'dspine2_fixed', 'dspine2_adaptive'])
    ap.add_argument('--tokens', type=int, default=128)
    ap.add_argument('--max-prompts', type=int, default=0)
    args = ap.parse_args()
    out_path = RES / 'step4_bench_md147.jsonl'
    tok = load_tok()
    prompts = build_prompts(tok)
    if args.max_prompts > 0:
        prompts = prompts[:args.max_prompts]
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    md = resolve_model_dir(None)
    eng = Qwen4Engine(str(V127), max_ctx=2048, kv_dtype='int4', verbose=False, model_dir=str(md))
    if args.mode == 'k0':
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
    print(f'[bench147] mode={args.mode} prompts={len(prompts)} vram={torch.cuda.memory_allocated()/2**30:.2f} GiB', flush=True)
    if args.mode == 'k0':
        run_k0(eng, prompts, args.tokens, out_path)
    else:
        run_spec(eng, prompts, args.tokens, args.mode, out_path)
    print(f'[bench147] {args.mode} DONE', flush=True)


if __name__ == '__main__':
    main()
