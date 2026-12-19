"""exp132 Step 1: 24-prompt Mia-11 smoke T=0.6/top_p=0.95/K=0 & K=2 benchmark with
the fused native HIP sampler+rejection kernel, compared per-prompt to the exp130
PyTorch-sampling baseline rows."""
from __future__ import annotations
import os, sys, json, time, gc, argparse, math
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt133/scripts')]
import torch
from common133 import V127, V128, MTP, RES
SMOKE_INPUTS = ROOT / 'exp_opt/exp_opt115/work/qwen4_smoke_inputs.json'
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_mtp import Qwen4MTP
from welq.engine.qwen4_spec import Qwen4SpecSession
from welq.engine.native_sampling import NativeSampler
from welq.engine.spec_sampling import sample_next_token
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step1_bench133.jsonl'
BEFORE = ROOT / 'exp_opt/exp_opt130/results/step2_bench130.jsonl'
TEMP = 0.6; TOP_P = 0.95; TOP_K = 0; WARM = 16; NTARGET = 128
CAT = {
    'Code Generation': 'Code/Diff/Agentic',
    'Code Editing': 'Code/Diff/Agentic',
    'Agentic Coding': 'Code/Diff/Agentic',
    'Tools (Parallel)': 'Tools/JSON',
    'Tools (Single)': 'Tools/JSON',
    'Tools (Multi-Step)': 'Tools/JSON',
    'Tools (No-Call)': 'Tools/JSON',
    'Mathematics': 'Math',
    'General Chat': 'Chat',
    'Multi-Turn Chat': 'Chat',
    'Short Chat': 'Chat',
}


def append(out, rec):
    print(json.dumps(rec, sort_keys=True), flush=True)
    with open(out, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def load_prompts():
    d = json.load(open(SMOKE_INPUTS))
    items = d['items']
    assert len(items) == 24, len(items)
    out = []
    for i, it in enumerate(items):
        ids = [int(x) for x in it['ids']]
        tp = int(it['tpos'][0])
        cat = CAT[it['domain']]
        out.append(dict(idx=i, item_id=it['id'], domain=it['domain'], category=cat,
                        prompt=ids[:tp], prompt_tokens=tp,
                        assistant_tokens=len(it['tpos'])))
    return out


def load_before():
    rows = [json.loads(l) for l in open(BEFORE) if l.strip()]
    out = {}
    for r in rows:
        if r.get('kind') != 'step2_bench130':
            continue
        out[(r['ckpt'], r['mode'], r['K'], r['idx'])] = r
    return out


@torch.no_grad()
def bench_k0_native(eng, sampler, prompt, seed, warm=WARM, n=NTARGET):
    eng.reset_state()
    eng.prefill_chunked(prompt, chunk_size=256)
    torch.cuda.synchronize()
    gen = torch.Generator(device=eng.device).manual_seed(int(seed))
    fb0 = sampler.fallbacks; calls0 = sampler.native_calls
    def one():
        t = sampler.sample_row(eng.logits, temperature=TEMP, top_p=TOP_P, top_k=TOP_K,
                               generator=gen)
        if t is None:
            t = int(sample_next_token(eng.logits, TEMP, TOP_P, TOP_K, generator=gen))
        return t
    cur = one()
    for _ in range(warm):
        eng.pre_step(cur); eng.graph.replay()
        cur = one()
    t0 = time.perf_counter()
    for _ in range(n):
        eng.pre_step(cur); eng.graph.replay()
        cur = one()
    wall = time.perf_counter() - t0
    return dict(tok_s=round(n / wall, 3), wall_s=round(wall, 4), emitted=n,
                emitted_target=n, rounds=n, accepted_drafts=0, acceptance_pct=0.0,
                tau=1.0, draft_ms=0.0, verify_ms=0.0, mtp_update_ms=0.0,
                rollback_ms=0.0, rollback_rounds=0,
                wall_ms_per_round=round(wall / n * 1000.0, 4),
                fallbacks=sampler.fallbacks - fb0, native_calls=sampler.native_calls - calls0)


@torch.no_grad()
def bench_mtp(sess, prompt, seed, warm=WARM, n=NTARGET):
    gen = torch.Generator(device=sess.eng.device).manual_seed(int(seed))
    sess.prefill_cached(prompt, chunk_size=256, cache=None, sync=True,
                        sample=True, temperature=TEMP, top_p=TOP_P, top_k=TOP_K,
                        generator=gen)
    fb0 = sess.sampler.fallbacks if sess.sampler is not None else 0
    calls0 = sess.sampler.native_calls if sess.sampler is not None else 0
    got = 0
    while got < warm:
        em, _ = sess.step_sampled(temperature=TEMP, top_p=TOP_P, top_k=TOP_K, generator=gen)
        got += len(em)
    s0 = len(sess.stats)
    out = []
    t0 = time.perf_counter()
    while len(out) < n:
        em, rec = sess.step_sampled(temperature=TEMP, top_p=TOP_P, top_k=TOP_K, generator=gen)
        out.extend(em)
    wall = time.perf_counter() - t0
    sts = sess.stats[s0:]
    rounds = len(sts)
    emitted_actual = len(out)
    acc = sum(int(s['accepted_drafts']) for s in sts)
    K = sess.K
    roll = sum(1 for s in sts if s['rollback'])
    rec = dict(tok_s=round(n / wall, 3), wall_s=round(wall, 4),
               emitted=emitted_actual, emitted_target=n, rounds=rounds,
               accepted_drafts=acc,
               acceptance_pct=round(100.0 * acc / max(1, rounds * K), 3),
               tau=round(emitted_actual / max(1, rounds), 4),
               draft_ms=round(sum(s['draft_ms'] for s in sts) / max(1, rounds), 4),
               verify_ms=round(sum(s['verify_ms'] for s in sts) / max(1, rounds), 4),
               mtp_update_ms=round(sum(s['mtp_update_ms'] for s in sts) / max(1, rounds), 4),
               rollback_ms=round(sum(s['rollback_us'] for s in sts) / max(1, rounds) / 1000.0, 4),
               rollback_rounds=roll,
               wall_ms_per_round=round(wall / max(1, rounds) * 1000.0, 4),
               fallbacks=((sess.sampler.fallbacks if sess.sampler is not None else 0) - fb0),
               native_calls=((sess.sampler.native_calls if sess.sampler is not None else 0) - calls0))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--ckpts', default='v127,v128')
    ap.add_argument('--ks', default='0,2')
    args = ap.parse_args()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    prompts = load_prompts()
    before = load_before()
    ckpts = {'v127': V127, 'v128': V128}
    ks = [int(x) for x in args.ks.split(',')]
    for name in args.ckpts.split(','):
        ck = ckpts[name]
        t0 = time.time()
        eng = Qwen4Engine(str(ck), max_ctx=8192, kv_dtype='bf16', verbose=False, model_dir=str(md))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        print(f'[bench133] {name} loaded {time.time()-t0:.1f}s', flush=True)
        sampler = NativeSampler(eng.ext, eng.device)
        if 0 in ks:
            for p in prompts:
                seed = 500000 + p['idx'] * 31 + 7
                r = bench_k0_native(eng, sampler, p['prompt'], seed)
                b = before[(name, 'sampled', 0, p['idx'])]
                rec = dict(kind='step1_bench133', ckpt=name, K=0, mode='sampled', **r,
                           idx=p['idx'], item_id=p['item_id'], domain=p['domain'],
                           category=p['category'], prompt_tokens=p['prompt_tokens'],
                           sampled=True, temperature=TEMP, top_p=TOP_P, top_k=TOP_K,
                           before_tok_s=b['tok_s'],
                           speedup=round(r['tok_s'] / b['tok_s'], 4))
                append(out, rec)
        if 2 in ks:
            mtp = Qwen4MTP(eng, MTP, max_ctx=8192, kv_mode=1, verbose=False)
            sess = Qwen4SpecSession(eng, mtp, K=2, verbose=False)
            for p in prompts:
                seed = 500000 + p['idx'] * 31 + 2 * 100 + 7
                r = bench_mtp(sess, p['prompt'], seed)
                b = before[(name, 'sampled', 2, p['idx'])]
                rec = dict(kind='step1_bench133', ckpt=name, K=2, mode='sampled', **r,
                           idx=p['idx'], item_id=p['item_id'], domain=p['domain'],
                           category=p['category'], prompt_tokens=p['prompt_tokens'],
                           sampled=True, temperature=TEMP, top_p=TOP_P, top_k=TOP_K,
                           before_tok_s=b['tok_s'],
                           speedup=round(r['tok_s'] / b['tok_s'], 4))
                append(out, rec)
            del sess, mtp; gc.collect(); torch.cuda.empty_cache()
        del eng; gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
